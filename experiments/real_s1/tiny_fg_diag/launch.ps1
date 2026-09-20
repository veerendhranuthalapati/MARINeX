# tiny_fg_diag — foreground tiny-gate with faulthandler + full stderr capture.
$ErrorActionPreference="Stop"
$r = "C:\Users\veere\Desktop\MARINeX"
$ed = Join-Path $r "experiments\real_s1\tiny_fg_diag"
$env:PYTHONUNBUFFERED="1"
$env:PYTHONWARNINGS="default"
& $r\.venv\Scripts\python.exe `
    -X faulthandler -u `
    $r\scripts\real_s1_train.py `
    --experiment tiny_fg_diag `
    --tiny --workers 0 --seed 42 `
    2>&1 | Tee-Object -FilePath (Join-Path $ed "logs\foreground.log")
$code = $LASTEXITCODE
Write-Output "=== foreground_exit_code=$code ==="
Add-Content -Path (Join-Path $ed "logs\foreground.log") -Value "exit_code=$code"
