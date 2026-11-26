# Start MARINeX live training dashboard (read-only, port 8765).
param(
    [string]$Experiment = "",
    [int]$Port = 8765
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$py = Join-Path $root ".venv312\Scripts\python.exe"
$args = @("scripts\real_s1_dashboard.py", "--port", $Port)
if ($Experiment) { $args += @("--experiment", $Experiment) }
$log = Join-Path $root "reports\real_s1_a2\dashboard.log"
$err = Join-Path $root "reports\real_s1_a2\dashboard.err.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$p = Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory $root `
    -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
$p.Id | Out-File (Join-Path $root "reports\real_s1_a2\dashboard.pid") -Encoding ascii -NoNewline
Write-Output "dashboard pid=$($p.Id) http://127.0.0.1:$Port/ log=$log"
