# MARINeX local dev — backend :8000 + frontend :5173 (from repo root)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv312\Scripts\python.exe"
$uvicorn = Join-Path $root ".venv312\Scripts\uvicorn.exe"

if (-not (Test-Path $uvicorn)) {
  Write-Host "Missing .venv312. Create venv and install backend/requirements.txt first."
  exit 1
}

Write-Host "Starting backend at http://127.0.0.1:8000 ..."
Start-Process -FilePath $uvicorn -ArgumentList @(
  "app.main:app", "--app-dir", "backend", "--reload", "--host", "127.0.0.1", "--port", "8000"
) -WorkingDirectory $root -WindowStyle Normal

Start-Sleep -Seconds 2

Write-Host "Starting frontend at http://127.0.0.1:5173 ..."
$frontend = Join-Path $root "frontend"
Start-Process -FilePath "npm" -ArgumentList @("run", "dev") -WorkingDirectory $frontend -WindowStyle Normal

Write-Host ""
Write-Host "Open: http://127.0.0.1:5173/"
Write-Host "API:  http://127.0.0.1:8000/api/v1/health"
Write-Host "Optional: set VITE_SKIP_INTRO=true in frontend/.env to skip cinematic intro."
