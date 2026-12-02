# Detached retrain v2 watchdog — alerts + optional agent wake loop (single instance).
param(
    [int]$IntervalSec = 90,
    [switch]$NoAutoFix
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not $env:MARINEX_DATA_ROOT) {
    $env:MARINEX_DATA_ROOT = Join-Path $env:USERPROFILE "marinex_data"
}
$logDir = Join-Path $env:MARINEX_DATA_ROOT "_retrain_v2"
$pidFile = Join-Path $logDir "watchdog.pid"
if (Test-Path $pidFile) {
    $old = Get-Content $pidFile -Raw -ErrorAction SilentlyContinue
    if ($old -match '^\d+$') {
        $p = Get-Process -Id ([int]$old) -ErrorAction SilentlyContinue
        if ($p -and $p.Path -like '*python*') {
            Write-Output "watchdog already running pid=$old"
            exit 0
        }
    }
}
$py = Join-Path $root ".venv312\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = Join-Path $root ".venv\Scripts\python.exe" }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$argv = @("scripts\retrain_v2_watchdog.py", "--loop", "$IntervalSec", "--ping-agent")
if (-not $NoAutoFix) { $argv += "--auto-fix" }
$log = Join-Path $logDir "watchdog.log"
$err = Join-Path $logDir "watchdog.err.log"
$p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
$p.Id | Out-File $pidFile -Encoding ascii -NoNewline
Write-Output "retrain_v2 watchdog pid=$($p.Id) interval=${IntervalSec}s auto_fix=$(-not $NoAutoFix)"