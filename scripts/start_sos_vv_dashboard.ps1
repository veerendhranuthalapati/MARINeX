# SOS VV Phase 0.9 live dashboard (reuses scripts/real_s1_dashboard.py).
param([int]$Port = 8765)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv312\Scripts\python.exe"
& $py scripts\real_s1_dashboard.py --track sos_vv --port $Port
