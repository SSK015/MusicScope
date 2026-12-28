$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $project
$python = Join-Path $project '.venv\Scripts\python.exe'
& $python (Join-Path $PSScriptRoot 'run_limited.py') --memory-mb 4096 --cpu-percent 25 --parallelism 2 -- $python -m pytest
exit $LASTEXITCODE
