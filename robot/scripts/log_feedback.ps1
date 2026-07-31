# Log the feedback-servo stream while the joints are moved by hand.
#
# Bare 'f' softens the servos (setServoP(P_SOFT)) and sets readFeedbackQ so
# measured angles print continuously. That side effect is normally a nuisance;
# here it is the point, because soft servos are what makes hand movement
# possible.
#
# Why hand movement rather than commanded positions: any non-f token clears
# readFeedbackQ and reattaches the servos (reaction.h:382-391), so 'm8 45'
# followed by 'fp' cannot work -- the 'fp' re-softens before the read. Measuring
# a *loaded holding* position needs a firmware change. Free motion does not.
#
# Measured stream rate: 4.0 Hz (250 ms per full sweep). readFeedback() does
# attach + delay(15) + 3 pulse measurements per servo, times nine joints. So a
# 40 s window is only ~160 samples -- sweep slowly.
#
# The prompts below are NOT visible to whoever is handling the robot; they go to
# whoever launched the script. So this does not rely on a countdown: it settles,
# then waits (up to ArmSec) until a joint actually deviates by TriggerDeg, and
# only then opens the MoveSec logging window. The settling samples double as the
# noise-floor measurement.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File log_feedback.ps1 -Port COM4
#   powershell -ExecutionPolicy Bypass -File log_feedback.ps1 -MoveSec 60

param(
    [string]$Port       = "COM4",
    [int]$Baud          = 115200,
    [int]$SettleSec     = 5,    # baseline / noise floor, before arming
    [int]$MoveSec       = 40,   # logging window, opened by detected movement
    [int]$ArmSec        = 120,  # give up if nothing moves within this
    [double]$TriggerDeg = 4.0,
    [string]$OutDir     = "captures"
)

$ErrorActionPreference = "Stop"

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$outPath = Join-Path $PSScriptRoot (Join-Path $OutDir "feedback-$stamp.tsv")
New-Item -ItemType Directory -Force -Path (Split-Path $outPath) | Out-Null

$sp = New-Object System.IO.Ports.SerialPort $Port, $Baud, "None", 8, "One"
$sp.DtrEnable = $false; $sp.RtsEnable = $false; $sp.ReadTimeout = 500
try { $sp.Open() } catch { Write-Host "OPEN FAILED: $($_.Exception.Message)"; exit 1 }

function WaitQuiet([int]$quietMs, [int]$capSec) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew(); $last = 0
    while ($sw.Elapsed.TotalSeconds -lt $capSec) {
        if ($sp.BytesToRead -gt 0) {
            $n = $sp.BytesToRead; $b = New-Object byte[] $n
            $sp.Read($b, 0, $n) | Out-Null
            $last = $sw.Elapsed.TotalMilliseconds
        } elseif (($sw.Elapsed.TotalMilliseconds - $last) -ge $quietMs) { return }
        else { Start-Sleep -Milliseconds 20 }
    }
}

Write-Host "=== waiting for the board to go quiet (boot takes ~20s if it just reset) ==="
WaitQuiet 2500 60
$sp.DiscardInBuffer()

$writer = New-Object System.IO.StreamWriter($outPath, $false)
$writer.WriteLine("# port=$Port baud=$Baud settle_sec=$SettleSec move_sec=$MoveSec trigger_deg=$TriggerDeg")
$writer.WriteLine("# columns: elapsed_ms<TAB>phase<TAB>values...")

Write-Host ""
Write-Host "=== sending bare 'f' -- THE SERVOS GO SOFT, SUPPORT THE ROBOT ==="
$sp.Write("f`n")

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$buf = ""
$lineCount = 0
$baseline = $null          # median-ish reference from the settle window
$settleRows = @()
$phase = "settle"
$triggerAt = $null
$deadline = $ArmSec

while ($sw.Elapsed.TotalSeconds -lt $deadline) {
    if ($sp.BytesToRead -le 0) { Start-Sleep -Milliseconds 2; continue }

    $n = $sp.BytesToRead; $b = New-Object byte[] $n
    $sp.Read($b, 0, $n) | Out-Null
    $buf += [System.Text.Encoding]::ASCII.GetString($b)

    while ($buf.Contains("`n")) {
        $i = $buf.IndexOf("`n")
        $line = $buf.Substring(0, $i).TrimEnd("`r")
        $buf = $buf.Substring($i + 1)
        if ($line.Trim().Length -eq 0) { continue }

        $el = [int]$sw.Elapsed.TotalMilliseconds
        $writer.WriteLine("$el`t$phase`t$line")
        $lineCount++

        # Parse the nine measured angles, if this line is one.
        $vals = @()
        foreach ($tok in ($line -split "[`t]")) {
            $t = $tok.Trim()
            if ($t.Length -eq 0) { continue }
            $d = 0.0
            if ([double]::TryParse($t, [ref]$d)) { $vals += $d } else { $vals = @(); break }
        }
        if ($vals.Count -ne 9) { continue }

        if ($phase -eq "settle") {
            $settleRows += ,$vals
            if ($sw.Elapsed.TotalSeconds -ge $SettleSec -and $settleRows.Count -ge 8) {
                # Reference = mean of the settle window, per joint.
                $baseline = @(0..8 | ForEach-Object {
                    $j = $_
                    ($settleRows | ForEach-Object { $_[$j] } | Measure-Object -Average).Average
                })
                $phase = "armed"
                Write-Host ""
                Write-Host ">>> ARMED after $($settleRows.Count) baseline samples."
                Write-Host ">>> MOVE A JOINT BY HAND. Logging starts the moment anything"
                Write-Host ">>> deviates by $TriggerDeg deg, then runs for $MoveSec s."
                Write-Host ">>> Sweep each leg slowly to both mechanical stops, then the head."
            }
        }
        elseif ($phase -eq "armed") {
            $maxDev = 0.0
            for ($j = 0; $j -lt 9; $j++) {
                $dev = [Math]::Abs($vals[$j] - $baseline[$j])
                if ($dev -gt $maxDev) { $maxDev = $dev }
            }
            if ($maxDev -ge $TriggerDeg) {
                $phase = "move"
                $triggerAt = $sw.Elapsed.TotalSeconds
                $deadline = $triggerAt + $MoveSec
                Write-Host ""
                Write-Host ">>> MOVEMENT DETECTED ($([Math]::Round($maxDev,1)) deg) at $([Math]::Round($triggerAt,1))s"
                Write-Host ">>> logging for $MoveSec s -- keep sweeping"
            }
        }
        elseif ($phase -eq "move") {
            if ($lineCount % 40 -eq 0) {
                $left = [Math]::Round($deadline - $sw.Elapsed.TotalSeconds, 0)
                Write-Host "    ...$lineCount lines, ${left}s left"
            }
        }
    }
}

$writer.Flush(); $writer.Close()

Write-Host ""
if ($null -eq $triggerAt) {
    Write-Host "!! No movement exceeded $TriggerDeg deg within ${ArmSec}s."
    Write-Host "!! The log still holds a baseline/noise-floor record."
}

Write-Host "=== restoring: ':' (P_HARD) then 'd' (rest) ==="
foreach ($t in ":", "d") {
    $sp.DiscardInBuffer(); Start-Sleep -Milliseconds 250
    $sp.Write($t + "`n"); Start-Sleep -Milliseconds 1000
    if ($sp.BytesToRead -gt 0) {
        $n = $sp.BytesToRead; $b = New-Object byte[] $n; $sp.Read($b,0,$n) | Out-Null
    }
}
$sp.Close()

Write-Host ""
Write-Host "lines logged : $lineCount"
Write-Host "wrote        : $outPath"
