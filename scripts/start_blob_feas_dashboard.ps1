# Live blob-feasibility monitor (read-only, port 8766 by default).
param([int]$Port = 8766)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not $env:MARINEX_DATA_ROOT) {
    $env:MARINEX_DATA_ROOT = Join-Path $env:USERPROFILE "marinex_data"
}
$py = Join-Path $root ".venv312\Scripts\python.exe"
$logDir = Join-Path $env:MARINEX_DATA_ROOT "_blob_feas"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "dashboard.log"
$err = Join-Path $logDir "dashboard.err.log"
$argv = @("scripts\real_s1_dashboard.py", "--track", "blob_feas", "--port", $Port)
$p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
$p.Id | Out-File (Join-Path $logDir "dashboard.pid") -Encoding ascii -NoNewline
Write-Output "blob_feas dashboard pid=$($p.Id) http://127.0.0.1:$Port/"