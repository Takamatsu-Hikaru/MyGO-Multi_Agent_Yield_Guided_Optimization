param(
    [string]$BindHost = '127.0.0.1',
    [int]$BindPort = 8765,
    [string]$RemoteHost = 'connect.westd.seetacloud.com',
    [int]$RemotePort = 31050,
    [string]$RemoteUser = 'root',
    [string]$RemotePasswordEnv = 'REMOTE_FLUX_PASSWORD',
    [string]$RemotePassword = '',
    [string]$CondaEnv = 'FLUX_BW',
    [string]$RemoteBaselineRepoRoot = '/root/TaylorSeer-FLUX',
    [string]$RemoteWorkRoot = '/root/autodl-tmp/mygov5_remote_flux',
    [int]$Steps = 1,
    [int]$Width = 512,
    [int]$Height = 512,
    [switch]$SkipFlopsEval
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspaceRoot = Split-Path -Parent $repoRoot
$pythonExe = Join-Path $workspaceRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $pythonExe)) {
    $pythonExe = 'python'
}

$env:PYTHONPATH = Join-Path $repoRoot 'src'
$env:RESEARCH_SCOUT_FLUX_REMOTE_HOST = $RemoteHost
$env:RESEARCH_SCOUT_FLUX_REMOTE_PORT = [string]$RemotePort
$env:RESEARCH_SCOUT_FLUX_REMOTE_USER = $RemoteUser
$env:RESEARCH_SCOUT_FLUX_REMOTE_PASSWORD_ENV = $RemotePasswordEnv
$env:RESEARCH_SCOUT_FLUX_REMOTE_CONDA_ENV = $CondaEnv
$env:RESEARCH_SCOUT_FLUX_REMOTE_BASELINE_REPO_ROOT = $RemoteBaselineRepoRoot
$env:RESEARCH_SCOUT_FLUX_REMOTE_WORK_ROOT = $RemoteWorkRoot
$env:RESEARCH_SCOUT_FLUX_STEPS = [string]$Steps
$env:RESEARCH_SCOUT_FLUX_WIDTH = [string]$Width
$env:RESEARCH_SCOUT_FLUX_HEIGHT = [string]$Height
if ($SkipFlopsEval) {
    $env:RESEARCH_SCOUT_FLUX_SKIP_FLOPS_EVAL = 'true'
}

if ($RemotePassword) {
    Set-Item -Path ("Env:" + $RemotePasswordEnv) -Value $RemotePassword
}

$passwordValue = [Environment]::GetEnvironmentVariable($RemotePasswordEnv)
if (-not $passwordValue) {
    throw "Environment variable '$RemotePasswordEnv' is not set. Pass -RemotePassword or set it before launching."
}

Write-Host "PYTHONPATH=$env:PYTHONPATH"
Write-Host "Remote FLUX host=$RemoteHost port=$RemotePort user=$RemoteUser env=$CondaEnv"
Write-Host "Default FLUX smoke: steps=$Steps size=${Width}x${Height} skip_flops_eval=$($SkipFlopsEval.IsPresent)"
Write-Host "Opening main frontend at http://$BindHost`:$BindPort"

& $pythonExe -m research_scout.frontend_server --host $BindHost --port $BindPort
