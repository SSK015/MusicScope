$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $project
$python = Join-Path $project '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Run scripts/setup.ps1 first.' }
if (!(Test-Path -LiteralPath 'frontend\dist\index.html')) { throw 'Frontend not built. Run scripts/setup.ps1.' }
$env:PYTHONPATH = Join-Path $project 'backend'
Write-Host 'MusicScope: http://127.0.0.1:8765 (Ctrl+C stops the server)'
& $python (Join-Path $PSScriptRoot 'run_limited.py') --memory-mb 8192 --cpu-percent 25 --parallelism 2 -- $python -m uvicorn musicscope.app:app --host 127.0.0.1 --port 8765
