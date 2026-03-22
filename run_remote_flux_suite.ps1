param(
    [Parameter(Mandatory = $true)]
    [string]$Prompt,
    [int]$Steps = 12,
    [int]$Width = 512,
    [int]$Height = 512,
    [double]$Guidance = 3.5,
    [int]$Seed = 0,
    [ValidateSet('flux-dev', 'flux-schnell')]
    [string]$ModelName = 'flux-dev',
    [string]$Host = 'connect.westd.seetacloud.com',
    [int]$Port = 31050,
    [string]$User = 'root',
    [string]$CondaEnv = 'FLUX_BW',
    [string]$PasswordEnv = 'REMOTE_FLUX_PASSWORD',
    [string]$AdoptRunDir = '',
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

$arguments = @(
    '-m', 'research_scout.cli',
    'remote-flux-suite',
    '--host', $Host,
    '--port', $Port,
    '--user', $User,
    '--password-env', $PasswordEnv,
    '--prompt', $Prompt,
    '--steps', $Steps,
    '--width', $Width,
    '--height', $Height,
    '--guidance', $Guidance,
    '--seed', $Seed,
    '--model-name', $ModelName,
    '--conda-env', $CondaEnv
)

if ($AdoptRunDir) {
    $arguments += @('--adopt-run-dir', $AdoptRunDir)
}

if ($SkipFlopsEval) {
    $arguments += '--skip-flops-eval'
}

& $pythonExe @arguments
