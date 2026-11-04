# Read-only one-line status for a REAL_S1 training run (pairs with
# scripts/run_real_s1_supervised.ps1). Reports only values found on disk / nvidia-smi.
param(
    [string]$Experiment = "full_20261104c_seed42",
    [string]$PidFile = ""
)
$root = Split-Path $PSScriptRoot -Parent
$runsDir = Join-Path $root "experiments\real_s1"
$expDir = Join-Path $runsDir $Experiment
$hist = Join-Path $expDir "history.csv"
$crash = Join-Path $expDir "logs\runtime_crash.json"
# Supervisor writes <runs>\<exp>_train.pid; fall back to a pid file inside the run dir.
$pidPath = if ($PidFile) { $PidFile } else { Join-Path $runsDir "${Experiment}_train.pid" }
if (-not (Test-Path $pidPath)) { $pidPath = Join-Path $expDir "train.pid" }

$alive = "no"
$rssMb = "?"
if (Test-Path $pidPath) {
    $trainPid = [int](Get-Content $pidPath -Raw).Trim()
    $proc = Get-Process -Id $trainPid -ErrorAction SilentlyContinue
    if ($proc) { $alive = "yes"; $rssMb = [math]::Round($proc.WorkingSet64 / 1MB, 0) }
}

$epoch = "?"; $trainLoss = "?"; $valIou = "?"
if (Test-Path $hist) {
    $rows = @(Import-Csv $hist)
    if ($rows.Count -gt 0) {
        $last = $rows[-1]
        $epoch = $last.epoch; $trainLoss = $last.train_loss; $valIou = $last.val_iou
    }
}

$stage = "?"
$gpuJsonl = Join-Path $expDir "logs\gpu_health.jsonl"
if (Test-Path $gpuJsonl) {
    try {
        $g = Get-Content $gpuJsonl -Tail 1 | ConvertFrom-Json
        $stage = "$($g.stage) ep=$($g.epoch) step=$($g.global_step) t=$($g.timestamp)"
    } catch { $stage = "unparsed" }
}

$diskFree = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
$smi = "n/a"
try {
    $smi = (nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits 2>$null)
} catch { $smi = "n/a" }

$crashNote = if (Test-Path $crash) { "CRASH_SIDECAR" } else { "ok" }
Write-Output ("MONITOR exp=$Experiment alive=$alive rss_MB=$rssMb epoch=$epoch train_loss=$trainLoss " +
    "val_iou=$valIou last=[$stage] disk_GB=$diskFree gpu=[$smi] crash=$crashNote")
