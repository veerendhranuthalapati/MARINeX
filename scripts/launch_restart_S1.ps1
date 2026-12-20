# Launch restart run S1 (identical to S0 except --scene-norm median + precomputed cache).
# Run order when cooling is confirmed: S0, then S1.
# Primary comparison: S1 vs S0 (paired scene bootstrap, with and without 0.10 cap); B0-ep18 is reference only.
# Pre-declared endpoint: PRIMARY = LAST epoch (10) evaluated on full 386-scene VAL; SECONDARY = best-by-subset epoch.
# Full VAL policy: run on LAST epoch always; run on best-by-subset epoch only if it differs from LAST.

param(
    [switch]$Foreground,
    [switch]$Resume,
    [switch]$PrintCommand,
    [switch]$ConfirmCoolingChanged
)

$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

if (-not $env:MARINEX_DATA_ROOT) {
    $env:MARINEX_DATA_ROOT = Join-Path $env:USERPROFILE "marinex_data"
}

$exp = "restart_S1_scenenorm_seed42"
$valSubset = Join-Path $root "reports\restart_plan_2026-12\val_subset_120_seed42.json"
$medianCache = Join-Path $root "reports\restart_plan_2026-12\scene_norm_medians_train_val.json"

if (-not (Test-Path $medianCache)) {
    throw "scene-norm median cache missing: $medianCache"
}

$trainArgs = @(
    "--epochs", "10",
    "--stop-after-epoch", "10",
    "--min-epochs-before-stop", "8",
    "--patience", "6",
    "--batch-size", "2",
    "--no-amp",
    "--crops", "4",
    "--positive-fraction", "0.5",
    "--eval-chunk-size", "4",
    "--eval-sync-every", "2",
    "--seed", "42",
    "--workers", "0",
    "--group-crops-by-scene",
    "--selection", "full_val",
    "--val-epoch-subset", "120",
    "--val-epoch-subset-file", $valSubset,
    "--val-full-on-best",
    "--train-cooldown-ms", "40",
    "--eval-cooldown-ms", "300",
    "--thermal-pause-c", "80",
    "--thermal-resume-c", "72",
    "--thermal-emergency-c", "90"
)

$extra = @(
    "--scene-norm", "median",
    "--scene-norm-cache", $medianCache
)

$py = Join-Path $root ".venv312\Scripts\python.exe"
$expDir = Join-Path $root "experiments\real_s1\$exp"
$modeArgs = @()
if ($Resume) { $modeArgs = @("--resume", "--require-resume") }

if ($PrintCommand) {
    @($py, "-u", "scripts\real_s1_train.py", "--experiment", $exp) + $modeArgs + $trainArgs + $extra | ConvertTo-Json
    exit 0
}

if (-not $ConfirmCoolingChanged) {
    throw "GPU HOLD: refusing to launch $exp until -ConfirmCoolingChanged is passed."
}

$freeGb = (Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'").FreeSpace / 1GB
if ($freeGb -lt 5.0) {
    throw ("Insufficient disk space on C: ({0:N2} GB free < 5.0 GB)" -f $freeGb)
}

if (-not $Resume -and ((Test-Path (Join-Path $expDir "checkpoints\checkpoint_last.pt")) -or (Test-Path (Join-Path $expDir "checkpoints\checkpoint_best.pt")))) {
    throw "Experiment checkpoint already exists. Fresh launch refused; use -Resume."
}

$trainArgs += $modeArgs
$sup = Join-Path $root "scripts\run_real_s1_supervised.ps1"

if ($Foreground) {
    & $sup -Experiment $exp -TrainArgs $trainArgs -ExtraArgs $extra
    exit $LASTEXITCODE
}

$logDir = Join-Path $env:MARINEX_DATA_ROOT "_restart_2026_12"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$wrapper = Join-Path $logDir "launch_$exp.ps1"
$body = @(
    "Set-Location '$($root -replace "'", "''")'",
    "`$env:MARINEX_DATA_ROOT = '$($env:MARINEX_DATA_ROOT -replace "'", "''")'",
    "& '$($sup -replace "'", "''")' -Experiment '$exp' -TrainArgs @("
)
foreach ($a in $trainArgs) { $body += "    '$($a -replace "'", "''")'," }
$body[-1] = $body[-1].TrimEnd(",")
$body += ") -ExtraArgs @("
foreach ($a in $extra) { $body += "    '$($a -replace "'", "''")'," }
$body[-1] = $body[-1].TrimEnd(",")
$body += ")"
$body | Set-Content $wrapper -Encoding UTF8

$out = Join-Path $logDir "${exp}_supervisor_launch.log"
$pidFile = Join-Path $logDir "${exp}_supervisor_outer.pid"
$specFile = Join-Path $logDir "launch_${exp}.json"
@{command=@("powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",$wrapper); log=$out; pid_file=$pidFile} | ConvertTo-Json -Depth 5 | Set-Content $specFile -Encoding UTF8
& $py (Join-Path $root "scripts\retrain_v2_process.py") spawn --spec $specFile
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output "launched $exp supervisor pid=$(Get-Content $pidFile)"
