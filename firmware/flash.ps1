param(
  [switch]$CompileOnly,   # build, print size, DO NOT upload
  [switch]$F32,           # build full-precision weights (f32 infer measured
                          # 29.1 ms on-device -- does NOT fit the 40 Hz loop; A/B only)
  [string]$ArduinoCli = 'arduino-cli',
  [string]$Port = 'COM4',
  [string]$BuildDir
)
# Bittle X firmware: build + flash (factory-era OpenCatEsp32 + this repo's
# patches) to $Port. Always build and upload together -- never skip the
# compile step and upload a binary that is older than the source tree.
# Prerequisite: $Port must be free (stop any bridge/policy-runner script
# that holds the serial port open before running this).
$Sketch = Join-Path $PSScriptRoot 'OpenCatEsp32'  # sketch dir must match its .ino's basename
if (-not $BuildDir) {
  $BuildDir = if ($F32) { Join-Path $env:TEMP 'bittle-build-factory-f32' }
              else      { Join-Path $env:TEMP 'bittle-build-factory' }
}
$FQBN = 'esp32:esp32:esp32:UploadSpeed=921600,CPUFreq=240,FlashFreq=80,FlashMode=qio,' +
        'FlashSize=4M,PartitionScheme=min_spiffs,DebugLevel=none,PSRAM=disabled'

# The on-board policy patch makes the generated weights header a hard
# prerequisite -- building without it (or with a stale model) walks an old
# policy on the robot.
$Weights = Join-Path $Sketch 'src\policyWeights.h'
if (-not (Test-Path $Weights)) {
  Write-Error 'src/policyWeights.h missing -- run sim/export_weights.py first'
  exit 1
}
$modelId = (Select-String -Path $Weights -Pattern 'POLICY_MODEL_ID "([^"]+)"').Matches[0].Groups[1].Value
Write-Output ("policy weights: {0}  ({1:N0} bytes, {2})" -f `
  $modelId, (Get-Item $Weights).Length, (Get-Item $Weights).LastWriteTime)

$extra = @()
if (-not $F32) { $extra = @('--build-property', 'compiler.cpp.extra_flags=-DPOLICY_F16') }
& $ArduinoCli compile --fqbn $FQBN --build-path $BuildDir @extra $Sketch
if ($LASTEXITCODE -ne 0) { Write-Error 'compile failed'; exit $LASTEXITCODE }
$bin = Get-Item (Join-Path $BuildDir 'OpenCatEsp32.ino.bin')
Write-Output ("binary: {0:N0} bytes  {1}" -f $bin.Length, $bin.LastWriteTime)
if ($CompileOnly) { Write-Output 'compile-only: skipping upload'; exit 0 }
& $ArduinoCli upload --fqbn $FQBN --port $Port --input-dir $BuildDir $Sketch
exit $LASTEXITCODE
