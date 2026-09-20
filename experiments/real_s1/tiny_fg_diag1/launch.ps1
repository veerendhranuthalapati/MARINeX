# tiny_fg_launch.ps1 — foreground REAL_S1_V1 tiny gate (25 ep) with full diagnostics.
# This IS the tiny gate: 16 real oil scenes, 25 epochs, workers=0, faulthandler.
# Run from repo root in a VS Code terminal:
#   powershell -ExecutionPolicy Bypass -File .\experiments\real_s1\tiny_fg_diag1\launch.ps1
$ErrorActionPreference = "Stop"
$root = "C:\Users\veere\Desktop\MARINeX"
$exp  = "tiny_fg_diag1"
$dir  = Join-Path $root "experiments\real_s1\$exp"
$logd = Join-Path $dir "logs"
New-Item -ItemType Directory -Force -Path $logd | Out-Null

$LOG = Join-Path $logd "foreground_terminal.log"
$py  = Join-Path $root ".venv\Scripts\python.exe"
$tr  = Join-Path $root "scripts\real_s1_train.py"

Write-Output ("[launch] foreground tiny gate --new --workers 0 @ {0}" -f (Get-Date -Format o)) | Tee-Object $LOG

& $py -X faulthandler -u $tr `
    --experiment $exp --new --tiny `
    --workers 0 `
    --batch-size 16 --crops 16 --tile 256 `
    --channels VV VH --normalize clip --clip-min -50.0 --clip-max 10.0 `
    --positive-fraction 0.5 --pos-weight -1.0 --max-pos-weight 50.0 `
    --epochs 25 --amp --seed 42 2>&1 | Tee-Object $LOG -Append

$code = $LASTEXITCODE
Write-Output ("[launch] EXIT code=$code @ {0}" -f (Get-Date -Format o)) | Tee-Object $LOG -Append
exit $code
