# 8h unattended retrain v2: dry-run gate, R1→R2→R3→R0.
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not $env:MARINEX_DATA_ROOT) {
    $env:MARINEX_DATA_ROOT = Join-Path $env:USERPROFILE "marinex_data"
}
$py = Join-Path $root ".venv312\Scripts\python.exe"
$logDir = Join-Path $env:MARINEX_DATA_ROOT "_retrain_v2"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$orchPid = Join-Path $logDir "campaign_unattended.pid"
if (Test-Path $orchPid) {
    $old = Get-Content $orchPid -Raw -ErrorAction SilentlyContinue
    if ($old -match '^\d+$') {
        $p = Get-Process -Id ([int]$old) -ErrorAction SilentlyContinue
        if ($p) {
            Write-Output "campaign_unattended already running pid=$old"
            exit 0
        }
    }
}
& (Join-Path $PSScriptRoot "start_retrain_v2_watchdog.ps1") -IntervalSec 90 | Out-Null
& (Join-Path $PSScriptRoot "start_retrain_v2_dashboard.ps1") -Port 8765 | Out-Null
$log = Join-Path $logDir "campaign_unattended_launch.log"
$err = Join-Path $logDir "campaign_unattended_launch.err.log"
$p = Start-Process -FilePath $py -ArgumentList @("-u", "scripts\retrain_v2_campaign_unattended.py") -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
$p.Id | Out-File $orchPid -Encoding ascii -NoNewline
Write-Output "campaign_unattended pid=$($p.Id) log=$log"