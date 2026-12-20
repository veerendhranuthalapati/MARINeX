# Wait for a REAL_S1 experiment to finish, then launch a screening run (does not touch the waiter target).
param(
    [string]$WaitExperiment = "b0_real_s1_unet_seed42",
    [string]$NextExperiment = "m1_supcon_unet_seed42",
    [string]$ResearchConfig = "configs/training/research/m1_supcon_v2_screening.yaml",
    [int]$Seed = 42,
    [int]$Epochs = 15,
    [int]$Patience = 5,
    [string]$RepoRoot = "C:\Users\veere\Desktop\MARINeX",
    [string]$DataRoot = "C:\Users\veere\marinex_data"
)

$ErrorActionPreference = "Stop"
Set-Location $RepoRoot
$env:MARINEX_DATA_ROOT = $DataRoot

$expDir = Join-Path $RepoRoot "experiments\real_s1\$WaitExperiment"
$logDir = Join-Path $RepoRoot "reports\real_s1\research_v2"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$waitLog = Join-Path $logDir "chain_wait_$WaitExperiment.log"
$launchLog = Join-Path $logDir "chain_launch_$NextExperiment.log"

function Write-Log([string]$msg) {
    $line = "$(Get-Date -Format o) $msg"
    Add-Content -Path $waitLog -Value $line
    Write-Host $line
}

Write-Log "waiting for $WaitExperiment (poll 120s)"
$sawTrainerRunning = $false

while ($true) {
    $done = Test-Path (Join-Path $expDir "DONE")
    $trainer = Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match [regex]::Escape($WaitExperiment) -and $_.CommandLine -match "real_s1_train" -and $_.WorkingSetSize -gt 50MB }
    if ($done) {
        Write-Log "gate open: DONE present trainer_alive=$([bool]$trainer)"
        break
    }
    if ($trainer) {
        $sawTrainerRunning = $true
    }
    if (-not $trainer -and $sawTrainerRunning) {
        $statusPath = Join-Path $expDir "run_status.json"
        if (Test-Path $statusPath) {
            try {
                $st = Get-Content $statusPath -Raw | ConvertFrom-Json
                if ($st.status -match 'COMPLETE|EARLY_STOP|THERMAL_ABORT|SENSOR_ERROR') {
                    Write-Log "gate open: run_status=$($st.status) (no DONE file)"
                    break
                }
            } catch { }
        }
        Write-Log "trainer stopped but experiment not finished (no DONE / terminal run_status); not chaining"
        exit 2
    }
    Start-Sleep -Seconds 120
}

$py = Join-Path $RepoRoot ".venv312\Scripts\python.exe"
$stdout = "$launchLog.stdout"
$stderr = "$launchLog.stderr"

$args = @(
    "-u", "scripts\real_s1_train.py",
    "--research-config", $ResearchConfig,
    "--experiment", $NextExperiment,
    "--new",
    "--selection", "full_val",
    "--seed", "$Seed",
    "--lr", "0.001",
    "--batch-size", "2",
    "--no-amp",
    "--crops", "4",
    "--positive-fraction", "0.5",
    "--epochs", "$Epochs",
    "--patience", "$Patience",
    "--workers", "0",
    "--tile", "256",
    "--base-features", "32",
    "--dice-mode", "per_sample",
    "--hard-negative-fraction", "0",
    "--pos-weight", "-1"
)

Write-Log "LAUNCH $NextExperiment epochs=$Epochs patience=$Patience config=$ResearchConfig"
$p = Start-Process -FilePath $py -ArgumentList $args -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru -WindowStyle Hidden
Write-Log "started pid=$($p.Id)"