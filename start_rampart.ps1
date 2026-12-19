param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8080,
    [switch]$RealUpstream
)

$ErrorActionPreference = "Stop"
$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment Python not found at $VenvPython"
}

if ($RealUpstream) {
    Write-Host "Starting Rampart gateway with configured upstream ($BindHost`:$Port)..." -ForegroundColor Cyan
    & $VenvPython -m cli.main serve --host $BindHost --port $Port
} else {
    Write-Host "Starting Rampart gateway with built-in demo upstream ($BindHost`:$Port)..." -ForegroundColor Green
    & $VenvPython -m cli.main serve --host $BindHost --port $Port --demo-upstream
}
