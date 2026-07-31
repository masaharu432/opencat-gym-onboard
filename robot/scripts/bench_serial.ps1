# Windows-side serial round-trip benchmark for a Bittle on stock firmware.
#
# Companion to probe.py --bench. That one runs inside WSL and therefore
# measures the usbipd-win path; this one talks to the COM port directly and
# gives the baseline to compare against.
#
# The RL control loop budget is 25 ms per step and the reference implementation
# spends three round trips inside it, so per-round-trip latency decides whether
# a transport is viable.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File bench_serial.ps1 -Port COM4
#   powershell -ExecutionPolicy Bypass -File bench_serial.ps1 -Port COM4 -Count 500 -Token j

param(
    [string]$Port  = "COM4",
    [int]$Baud     = 115200,
    [int]$Count    = 200,
    [string]$Token = "j",
    [int]$QuietMs  = 6,     # only used with -Quiet
    [switch]$Quiet          # legacy: declare the reply done after QuietMs of
                            # silence. Adds QuietMs to every sample, so the
                            # default (content-based completion) is preferred.
)

$ErrorActionPreference = "Stop"

$sp = New-Object System.IO.Ports.SerialPort $Port, $Baud, "None", 8, "One"
$sp.DtrEnable = $false
$sp.RtsEnable = $false
$sp.ReadTimeout = 500
try { $sp.Open() } catch {
    Write-Output "OPEN FAILED: $($_.Exception.Message)"
    Write-Output "(the Petoi desktop app or another program may be holding $Port)"
    exit 1
}

function ReadUntilQuiet([int]$quietMs, [int]$timeoutMs) {
    $sb = New-Object System.Text.StringBuilder
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $lastRx = $null
    while ($sw.Elapsed.TotalMilliseconds -lt $timeoutMs) {
        if ($sp.BytesToRead -gt 0) {
            $n = $sp.BytesToRead
            $buf = New-Object byte[] $n
            $sp.Read($buf, 0, $n) | Out-Null
            [void]$sb.Append([System.Text.Encoding]::ASCII.GetString($buf))
            $lastRx = $sw.Elapsed.TotalMilliseconds
        } elseif ($null -ne $lastRx -and ($sw.Elapsed.TotalMilliseconds - $lastRx) -ge $quietMs) {
            break
        }
    }
    return $sb.ToString()
}

# Stop the instant the reply is recognisable, rather than waiting for the line
# to fall silent. Waiting for silence adds the whole quiet window to every
# sample -- a measurement artifact, not transport latency.
function ReadUntilValid([int]$timeoutMs) {
    $sb = New-Object System.Text.StringBuilder
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalMilliseconds -lt $timeoutMs) {
        if ($sp.BytesToRead -gt 0) {
            $n = $sp.BytesToRead
            $buf = New-Object byte[] $n
            $sp.Read($buf, 0, $n) | Out-Null
            [void]$sb.Append([System.Text.Encoding]::ASCII.GetString($buf))
            if (IsValidReply $sb.ToString()) { break }
        }
    }
    return $sb.ToString()
}

# A valid 'j' reply carries a row of 16 comma-separated integers. The firmware
# also emits unsolicited "Low power" warnings while the battery is off, so
# samples must be validated or the measurement is polluted.
function IsValidReply([string]$s) {
    foreach ($line in $s -split "`r?`n") {
        $tok = ($line -split "[,`t]") | Where-Object { $_.Trim().Length -gt 0 }
        if ($tok.Count -eq 16) {
            $allInt = $true
            foreach ($t in $tok) { $i = 0; if (-not [int]::TryParse($t.Trim(), [ref]$i)) { $allInt = $false; break } }
            if ($allInt) { return $true }
        }
    }
    return $false
}

Write-Output "=== bench: '$Token' x$Count on $Port @ $Baud baud (Windows, direct COM) ==="
Start-Sleep -Milliseconds 300
$sp.DiscardInBuffer()

# The first exchange after idle is not representative.
for ($i = 0; $i -lt 5; $i++) {
    $sp.DiscardInBuffer(); $sp.Write($Token + "`n")
    if ($Quiet) { ReadUntilQuiet $QuietMs 500 | Out-Null } else { ReadUntilValid 500 | Out-Null }
}

$samples = New-Object System.Collections.Generic.List[double]
$sizes   = New-Object System.Collections.Generic.List[int]
$dropped = 0

for ($i = 0; $i -lt $Count; $i++) {
    $sp.DiscardInBuffer()
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $sp.Write($Token + "`n")
    $reply = if ($Quiet) { ReadUntilQuiet $QuietMs 500 } else { ReadUntilValid 500 }
    $ms = $sw.Elapsed.TotalMilliseconds
    if ($reply.Length -gt 0 -and (IsValidReply $reply)) {
        $samples.Add($ms); $sizes.Add($reply.Length)
    } else {
        $dropped++
    }
}
$sp.Close()

if ($samples.Count -eq 0) {
    Write-Output "No valid replies out of $Count. Wrong token or port."
    exit 2
}

$sorted = $samples | Sort-Object
function Pct([double]$p) {
    $idx = [Math]::Min($sorted.Count - 1, [int]($sorted.Count * $p))
    return $sorted[$idx]
}
$avgSize = ($sizes | Measure-Object -Average).Average
$wireMs  = $avgSize * 10.0 / $Baud * 1000.0
$p50 = Pct 0.50; $p95 = Pct 0.95; $mx = $sorted[$sorted.Count - 1]

Write-Output ""
Write-Output ("valid replies : {0}/{1}   (dropped {2}: unsolicited output or timeout)" -f $samples.Count, $Count, $dropped)
Write-Output ("reply size    : {0:N0} bytes avg" -f $avgSize)
Write-Output ("  wire time   : {0:N1} ms   (size x 10 bits / {1} baud)" -f $wireMs, $Baud)
Write-Output ("  overhead    : {0:N1} ms   (median minus wire time)" -f ($p50 - $wireMs))
Write-Output ("round trip    : p50 {0:N1}   p95 {1:N1}   max {2:N1}  ms" -f $p50, $p95, $mx)
Write-Output ""
$budget = 25.0
Write-Output ("Against the {0:N0} ms step budget:" -f $budget)
Write-Output ("  1 round trip  -> {0:N0}% of budget" -f ($p50 / $budget * 100))
$three = $p50 * 3
$verdict = if ($three -gt $budget) { "  -- DOES NOT FIT" } else { "" }
Write-Output ("  3 round trips -> {0:N0}% of budget{1}" -f ($three / $budget * 100), $verdict)
