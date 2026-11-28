$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Create .venv and install requirements.txt as described in README.md.'
}
& $python -m quantum_pilot.experiment all
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed; inspect the printed error.' }
& $python -m quantum_pilot.demo
if ($LASTEXITCODE -ne 0) { throw 'Video recording failed.' }
& $python -m quantum_pilot.report
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed.' }
Start-Process (Join-Path $PSScriptRoot 'results\REPORT.html')
