# MARINeX local dev — backend :8000 + frontend :5173 (from repo root)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv312\Scripts\python.exe"
$uvicorn = Join-Path $root ".venv312\Scripts\uvicorn.exe"

if (-not (Test-Path $uvicorn)) {
  Write-Host "Missing .venv312. Create venv and install backend/requirements.txt first."
  exit 1
}

$backendPort = 8000
$localEnvPath = Join-Path $root "frontend\.env.local"
if (Test-Path -LiteralPath $localEnvPath) {
  $proxyLine = Get-Content -LiteralPath $localEnvPath | Where-Object { $_ -match '^\s*MARINEX_BACKEND_PROXY\s*=' } | Select-Object -Last 1
  if ($proxyLine) {
    if ($proxyLine -notmatch '^\s*MARINEX_BACKEND_PROXY\s*=\s*http://127\.0\.0\.1:(\d+)\s*$') {
      throw "MARINEX_BACKEND_PROXY must be a local URL such as http://127.0.0.1:8021."
    }
    $backendPort = [int]$Matches[1]
  }
}

$backendInUse = Get-NetTCPConnection -LocalPort $backendPort -State Listen -ErrorAction SilentlyContinue
if ($backendInUse) {
  Write-Host "A service is already listening on backend port $backendPort; leaving it untouched."
} else {
  Write-Host "Starting backend at http://127.0.0.1:$backendPort ..."
  Start-Process -FilePath $uvicorn -ArgumentList @(
    "app.main:app", "--app-dir", "backend", "--reload", "--host", "127.0.0.1", "--port", "$backendPort"
  ) -WorkingDirectory $root -WindowStyle Hidden
}

Start-Sleep -Seconds 2

Write-Host "Starting frontend at http://127.0.0.1:5173 ..."
$frontend = Join-Path $root "frontend"
$frontendInUse = Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue
if (-not $frontendInUse) {
  Start-Process -FilePath "npm.cmd" -ArgumentList @("run", "dev") -WorkingDirectory $frontend -WindowStyle Hidden
} else {
  Write-Host "Frontend port 5173 is already in use; leaving it untouched."
}

Write-Host ""
Write-Host "Open: http://127.0.0.1:5173/"
Write-Host "API:  http://127.0.0.1:$backendPort/api/v1/health"
Write-Host "Optional: set VITE_SKIP_INTRO=true in frontend/.env to skip cinematic intro."
