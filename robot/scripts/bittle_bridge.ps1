# COM <-> TCP bridge so WSL Python can reach the robot without usbipd.
# Single client at a time; restarts listening when the client disconnects.
#
# -Port/-Baud/-TcpPort default to this project's own bench (COM4, 921600 baud,
# 4160); point -Port at your own robot's COM port. run_policy.py's --host/
# --port must match whatever -TcpPort this is started with.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File bittle_bridge.ps1 -Port COM4
#   powershell -ExecutionPolicy Bypass -File bittle_bridge.ps1 -Port COM7 -TcpPort 4160
param([string]$Port = "COM4", [int]$Baud = 921600, [int]$TcpPort = 4160)
$ErrorActionPreference = "Stop"
function Open-Serial {
    while ($true) {
        try {
            $p = New-Object System.IO.Ports.SerialPort $Port, $Baud, "None", 8, "One"
            $p.DtrEnable = $false; $p.RtsEnable = $false
            $p.ReadTimeout = 1; $p.WriteTimeout = 500
            $p.Open()
            Write-Host "serial $Port @ $Baud open"
            return $p
        } catch {
            Write-Host "serial open failed ($($_.Exception.Message)); retry in 2 s"
            Start-Sleep -Seconds 2
        }
    }
}
$sp = Open-Serial

$listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Any, $TcpPort)
$listener.Start()
Write-Host "listening on 0.0.0.0:$TcpPort  (Ctrl+C to stop)"

$buf = New-Object byte[] 4096
while ($true) {
    $client = $listener.AcceptTcpClient()
    $client.NoDelay = $true
    $ns = $client.GetStream()
    Write-Host "client connected"
    if (-not $sp.IsOpen) { try { $sp.Dispose() } catch {}; $sp = Open-Serial }
    try { $sp.DiscardInBuffer() } catch { $sp = Open-Serial }
    try {
        $idle = 0
        while ($client.Connected) {
            $moved = $false
            if ($ns.DataAvailable) {
                $n = $ns.Read($buf, 0, $buf.Length)
                if ($n -le 0) { break }
                $sp.Write($buf, 0, $n)
                $moved = $true
            }
            $avail = $sp.BytesToRead
            if ($avail -gt 0) {
                $n = [Math]::Min($avail, $buf.Length)
                $r = $sp.Read($buf, 0, $n)
                $ns.Write($buf, 0, $r)
                $moved = $true
            }
            # busy-poll: Start-Sleep has ~15.6 ms granularity which killed the
            # loop budget. Sleep(0) yields the core without the timer penalty;
            # back off to a real sleep only after ~50 ms of silence.
            if ($moved) { $idle = 0 }
            elseif (++$idle -lt 5000) { [System.Threading.Thread]::Sleep(0) }
            else {
                [System.Threading.Thread]::Sleep(1)
                # Connected does not notice a closed peer; Poll+Available does.
                if ($client.Client.Poll(0, [System.Net.Sockets.SelectMode]::SelectRead) `
                    -and $client.Client.Available -eq 0) { break }
            }
        }
    } catch { Write-Host "client error: $($_.Exception.Message)" }
    $client.Close()
    Write-Host "client disconnected"
}
