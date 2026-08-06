param(
    [ValidateRange(1, 10000)]
    [int]$Count = 100,
    [ValidateRange(64, 8192)]
    [int]$Width = 1024,
    [ValidateRange(64, 8192)]
    [int]$Height = 768,
    [ValidateRange(1, 4096)]
    [int]$RenderSamples = 16,
    [ValidateRange(1, 100)]
    [int]$MaxSeedAttempts = 12,
    [string]$WslDistro = $(if ($env:FACADE_WSL_DISTRO) { $env:FACADE_WSL_DISTRO } else { "Ubuntu-24.04" }),
    [string]$BlenderProcPath = $env:FACADE_BLENDERPROC,
    [string]$PythonPath = $env:FACADE_HOST_PYTHON
)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$generator = Join-Path $projectRoot "scripts\generate_oblique_street_showcase_100.py"

if (-not $PythonPath) {
    $venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venvPython) {
        $PythonPath = $venvPython
    } else {
        $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($pythonCommand) {
            $PythonPath = $pythonCommand.Source
        }
    }
}
if (-not $PythonPath -or -not (Test-Path -LiteralPath $PythonPath)) {
    throw "Python 3.11+ was not found. Create .venv and run: .\.venv\Scripts\python.exe -m pip install -e ."
}

Set-Location $projectRoot

Write-Host "[1/3] Checking host Python and WSL..."
& $PythonPath -c "import sys; assert sys.version_info >= (3, 11); import PIL"
if ($LASTEXITCODE -ne 0) { throw "Host Python must be 3.11+ with project dependencies installed." }
wsl.exe -d $WslDistro -- bash -lc "printf WSL-ready"
if ($LASTEXITCODE -ne 0) { throw "WSL distribution '$WslDistro' is unavailable." }

Write-Host "[2/3] Generating, validating, and resuming $Count oblique street-scene samples..."
$generatorArgs = @(
    $generator,
    "--count", $Count,
    "--width", $Width,
    "--height", $Height,
    "--render-samples", $RenderSamples,
    "--max-seed-attempts", $MaxSeedAttempts,
    "--wsl-distro", $WslDistro
)
if ($BlenderProcPath) { $generatorArgs += @("--blenderproc", $BlenderProcPath) }
& $PythonPath @generatorArgs
if ($LASTEXITCODE -ne 0) {
    throw "Generation stopped. Rerun this same command to continue from manifest.progress.jsonl."
}

Write-Host "[3/3] Verifying the completed shareable package..."
$shareRoot = Join-Path $projectRoot "outputs\oblique_street_floorline_${Count}_share"
$manifest = Join-Path $shareRoot "manifest.jsonl"
$validated = (Get-Content -LiteralPath $manifest | Where-Object { $_.Trim() }).Count
if ($validated -ne $Count) { throw "Expected $Count manifest records, found $validated." }

$zip = "${shareRoot}.zip"
$sheet = Join-Path $shareRoot "contact_sheet.png"
Write-Host "Finished."
Write-Host "Validated samples: $validated/$Count"
Write-Host "ZIP: $zip"
Write-Host "Contact sheet: $sheet"
