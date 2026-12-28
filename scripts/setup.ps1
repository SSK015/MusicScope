param([ValidateSet('cuda','cpu')][string]$Device = 'cuda')
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $project
$bootstrap = (Get-Command python).Source
$versionOK = & $bootstrap -c "import sys; print('yes' if (3, 10) <= sys.version_info[:2] <= (3, 12) else 'no')"
if ($versionOK -ne 'yes') { throw 'MusicScope requires Python 3.10-3.12 on Windows; Python 3.11 is recommended.' }
$limiter = Join-Path $PSScriptRoot 'run_limited.py'
function Limited([string[]]$Payload) {
    & $bootstrap $limiter --memory-mb 4096 --cpu-percent 25 --parallelism 2 -- @Payload
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $($Payload -join ' ')" }
}
if (!(Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    Limited @($bootstrap,'-m','venv','.venv')
}
$python = Join-Path $project '.venv\Scripts\python.exe'
Limited @($python,'-m','ensurepip','--upgrade')
$index = if ($Device -eq 'cuda') { 'https://download.pytorch.org/whl/cu124' } else { 'https://download.pytorch.org/whl/cpu' }
Limited @($python,'-m','pip','install','torch==2.5.1','torchaudio==2.5.1','--index-url',$index)
Limited @($python,'-m','pip','install','-r','requirements.lock.txt')
Push-Location -LiteralPath (Join-Path $project 'frontend')
try {
    Limited @('cmd.exe','/c','npm','ci','--no-audit','--no-fund')
    Limited @('cmd.exe','/c','npm','run','build')
} finally { Pop-Location }
Write-Host 'Ready. Run .\scripts\start.ps1. Models download on first analysis.'
