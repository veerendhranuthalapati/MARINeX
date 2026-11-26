# Phase 0.9 overnight launcher — single instance; stability + smoke + full train inside Python.
param(
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$ExpDir = Join-Path $Root "experiments\ml_v2\sos_vv_baseline_seed42"
$Lock = Join-Path $ExpDir "training.lock"
$Latch = Join-Path $Root "artifacts\ml_v2\thermal_emergency_latch.json"
$Log = Join-Path $ExpDir "launcher.log"

if (Test-Path $Latch) {
    Write-Host "ABORT: thermal emergency latch present."
    exit 3
}

$lockExists = Test-Path $Lock
if ($lockExists -and (-not $Resume)) {
    Write-Host "ABORT: training.lock exists."
    exit 1
}

$running = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match "ml_v2_phase09_sos_baseline_train.py" }
if ($running -and (-not $Resume)) {
    Write-Host ("ABORT: phase09 trainer already running: {0}" -f ($running.ProcessId -join ", "))
    exit 1
}

if ($env:MARINEX_DATA_ROOT) {
    # keep user setting
} else {
    $env:MARINEX_DATA_ROOT = Join-Path $env:USERPROFILE "marinex_data"
}
New-Item -ItemType Directory -Force -Path $ExpDir | Out-Null

Write-Host "Phase 0.9 overnight launcher (86/80/90 thermal policy)."
Write-Host "Monitor: scripts/ml_v2_live_monitor.ps1"
Write-Host "Log: $Log"

$py = Join-Path $Root ".venv312\Scripts\python.exe"
$supArgs = @("scripts\ml_v2_phase09_thermal_supervisor.py")
if ($Resume) {
    $supArgs += "--resume"
}

& $py @supArgs 2>&1 | Tee-Object -FilePath $Log
exit $LASTEXITCODE
