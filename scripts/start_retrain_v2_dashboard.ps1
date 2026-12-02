# Live retrain campaign v2 monitor — same UI as REAL_S1 training (epochs, GPU, losses).
param([int]$Port = 8765, [string]$Experiment = "")
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not $env:MARINEX_DATA_ROOT) {
    $env:MARINEX_DATA_ROOT = Join-Path $env:USERPROFILE "marinex_data"
}
$py = Join-Path $root ".venv312\Scripts\python.exe"
$logDir = Join-Path $env:MARINEX_DATA_ROOT "_retrain_v2"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$dashPidFile = Join-Path $logDir "dashboard.pid"
if (Test-Path $dashPidFile) {
    $old = Get-Content $dashPidFile -Raw -ErrorAction SilentlyContinue
    if ($old -match '^\d+$') {
        $p = Get-Process -Id ([int]$old) -ErrorAction SilentlyContinue
        if ($p) {
            Write-Output "dashboard already running pid=$old http://127.0.0.1:$Port/"
            if (Test-Path (Join-Path $PSScriptRoot "start_retrain_v2_watchdog.ps1")) {
                & (Join-Path $PSScriptRoot "start_retrain_v2_watchdog.ps1") -IntervalSec 90 | Out-Null
            }
            exit 0
        }
    }
}
$argv = @("scripts\real_s1_dashboard.py", "--track", "retrain_v2", "--port", $Port)
if ($Experiment) { $argv += @("--experiment", $Experiment) }
$log = Join-Path $logDir "dashboard.log"
$err = Join-Path $logDir "dashboard.err.log"
$p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
$p.Id | Out-File (Join-Path $logDir "dashboard.pid") -Encoding ascii -NoNewline
Write-Output "retrain_v2 dashboard pid=$($p.Id) http://127.0.0.1:$Port/ (track=retrain_v2)"
$wp = Join-Path $PSScriptRoot "start_retrain_v2_watchdog.ps1"
if (Test-Path $wp) {
    & $wp -IntervalSec 90 | Out-Null
}