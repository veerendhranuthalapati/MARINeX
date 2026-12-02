# Guarded C0 launch — validate full preflight, then spawn via campaign controller.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not $env:MARINEX_DATA_ROOT) { $env:MARINEX_DATA_ROOT = Join-Path $env:USERPROFILE "marinex_data" }
$venv = Join-Path $root ".venv312\Scripts\python.exe"
$logDir = Join-Path $root "experiments\runs\2026-12-02_control_pw_auto_seed42\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$out = Join-Path $logDir "launch_stdout.log"
$err = Join-Path $logDir "launch_stderr.log"
& $venv scripts\post_audit_campaign_controller.py --launch --phase C0 1> $out 2> $err
if ($LASTEXITCODE -ne 0) {
    Get-Content $out, $err -ErrorAction SilentlyContinue
    throw "Guarded C0 launch refused (exit $LASTEXITCODE). See $out and $err"
}
Get-Content $out