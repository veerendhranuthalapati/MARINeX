# watch_tiny.ps1 — live REAL_S1_V1 tiny-gate progress for the VS Code terminal.
#   powershell -ExecutionPolicy Bypass -File .\experiments\real_s1\tiny_fg_diag1\watch_tiny.ps1
# Prints a compact progress line every 2 s; Ctrl+C to quit (training keeps running).
$exp = "C:\Users\veere\Desktop\MARINeX\experiments\real_s1\tiny_fg_diag1"
$hist = Join-Path $exp "history.csv"
$logt = Join-Path $exp "logs\training.log"

$last = 0
while ($true) {
    $row = ""
    $done = 0
    if (Test-Path $hist) {
        $lines = @(Get-Content $hist)
        $done = $lines.Count - 1
        if ($done -gt 0) { $row = $lines[-1] }
    }
    $prog = [math]::Round(($done / 25) * 100, 1)
    $barW = 30; $filled = [math]::Floor($barW * $done / 25)
    $bar = ("#" * $filled).PadRight($barW, "-")

    $alive = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" `
              -ErrorAction SilentlyContinue | Where-Object {
                  $_.CommandLine -like "*real_s1_train*" }).Count

    Write-Host ("[{0,3}%] [{1}] epochs={2}/25  status={3}  dice={4}" -f
        $prog, $bar, $done,
        $(if ($alive -gt 0) { "RUNNING" } else { "STOPPED" }),
        $(if ($row) { ($row -split ",")[3] } else { "n/a" }))

    if ($done -ne $last) { $last = $done; Write-Host ("   -> " + $row) }
    Start-Sleep -Seconds 2
}
