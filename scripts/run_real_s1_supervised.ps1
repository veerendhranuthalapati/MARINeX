# Crash-resume supervisor for REAL_S1 training on this host.
# The host has a documented native-AV instability (docs/REAL_S1_CUDA_STABILITY_REPORT.md);
# each training attempt resumes from checkpoints/checkpoint_last.pt (per-epoch, atomic)
# or, if an epoch trained but its validation was interrupted, from checkpoint_preeval.pt.
# No metrics are produced here; all numbers come from scripts/real_s1_train.py.
#
# GPU safety is NOT configured here: the trainer inherits configs/gpu_safety.yaml
# (pause / resume / emergency stop) and refuses looser flags. Exit code 3 means a
# thermal emergency stop: this supervisor then waits until the GPU is at or below
# supervisor_cooldown_c for at least supervisor_min_cooldown_s before resuming, and
# gives up after supervisor_max_emergency_stops.
#
# Usage (from a PowerShell prompt at the repo root):
#   & .\scripts\run_real_s1_supervised.ps1 -Experiment <new_id> -ExtraArgs @("--hard-negative-index", "<path>", "--hard-negative-fraction", "0.5")
param(
    [Parameter(Mandatory = $true)][string]$Experiment,
    [int]$MaxAttempts = 200,
    [int]$CooldownS = 60,
    # Baseline-identical training settings (full_20261105_slow_seed42) minus the
    # retired 48-scene VAL cap and the retired per-run thermal flags.
    [string[]]$TrainArgs = @(
        "--epochs", "30", "--batch-size", "2", "--no-amp", "--crops", "4",
        "--eval-chunk-size", "4", "--eval-sync-every", "2", "--seed", "42",
        "--workers", "0",
        "--train-cooldown-ms", "250", "--eval-cooldown-ms", "500"
    ),
    [string[]]$ExtraArgs = @(),
    [switch]$CampaignV2
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$py = Join-Path $root ".venv312\Scripts\python.exe"
$expDir = Join-Path $root "experiments\real_s1\$Experiment"
$supLog = Join-Path $root "experiments\real_s1\${Experiment}_supervisor.log"
$env:PYTHONFAULTHANDLER = "1"
$ThermalExit = 3

if ($CampaignV2) {
    # Campaign-only hardening. Legacy entrypoints retain their original defaults.
    $ErrorActionPreference = 'Stop'
    New-Item -ItemType Directory -Force -Path $expDir | Out-Null
    $supLog = Join-Path $expDir 'supervisor.log'
    function CampaignLog([string]$message) {
        $line = "$(Get-Date -Format o) $message"
        Add-Content -LiteralPath $supLog -Value $line -Encoding UTF8
        Write-Output $line
    }
    $manager = Join-Path $root 'scripts\retrain_v2_process.py'
    $supLock = Join-Path $root "experiments\real_s1\.retrain_v2_supervisor_$Experiment.lock"
    & $py $manager claim --path $supLock --pid $PID --job ($Experiment -replace '^v2_', '')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class CampaignAwake { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags); }'
    if ([CampaignAwake]::SetThreadExecutionState([uint32]2147483649) -eq 0) { throw 'Keep-awake request failed' }
    $statePath = Join-Path $expDir 'supervisor_state.json'
    $attempts = 0
    if (Test-Path $statePath) { $attempts = [int](Get-Content $statePath -Raw | ConvertFrom-Json).attempts }
    CampaignLog "supervisor start pid=$PID max_attempts=3 backoff=120s; keep-awake active (lid sleep still applies)"
    try {
        while ($attempts -lt 3) {
            if (Test-Path (Join-Path $expDir 'STOP')) { CampaignLog 'STOP present; no restart'; exit 85 }
            if (Test-Path (Join-Path $expDir 'DONE')) { CampaignLog 'DONE present'; exit 0 }
            $hasCheckpoint = (Test-Path (Join-Path $expDir 'checkpoints\checkpoint_last.pt')) -or (Test-Path (Join-Path $expDir 'checkpoints\checkpoint_preeval.pt'))
            if ($attempts -gt 0 -and -not $hasCheckpoint) {
                CampaignLog 'No checkpoint available after crash; refusing a fresh restart'; exit 86
            }
            $modeArgs = @()
            if ($hasCheckpoint) { $modeArgs = @('--resume', '--require-resume') }
            $attempts++
            @{ pid=$PID; attempts=$attempts; start=(Get-Date).ToUniversalTime().ToString('o') } | ConvertTo-Json | Set-Content $statePath -Encoding UTF8
            $attemptLog = Join-Path $expDir "attempt_$attempts.log"
            $pidFile = Join-Path $expDir "attempt_$attempts.pid"
            $specPath = Join-Path $expDir "attempt_$attempts.spawn.json"
            $command = @($py, '-u', (Join-Path $root 'scripts\real_s1_train.py'), '--experiment', $Experiment, '--campaign-v2') + $modeArgs + $TrainArgs + $ExtraArgs
            @{ command=$command; log=$attemptLog; pid_file=$pidFile } | ConvertTo-Json -Depth 5 | Set-Content $specPath -Encoding UTF8
            CampaignLog "attempt=$attempts command=$($command -join ' ')"
            & $py $manager spawn --spec $specPath
            if ($LASTEXITCODE -ne 0) { CampaignLog 'detached launch failed'; exit $LASTEXITCODE }
            $childId = [int](Get-Content $pidFile -Raw)
            $childId | Set-Content (Join-Path $root "experiments\real_s1\${Experiment}_train.pid") -Encoding ascii
            $child = Get-Process -Id $childId -ErrorAction SilentlyContinue
            $rc = 1
            if ($child) {
                $null = $child.Handle
                $child.WaitForExit()
                if ($null -ne $child.ExitCode) { $rc = $child.ExitCode }
            }
            CampaignLog "attempt=$attempts trainer_pid=$childId exit=$rc"
            if (Test-Path (Join-Path $expDir 'DONE')) { CampaignLog 'training complete'; exit 0 }
            if (Test-Path (Join-Path $expDir 'STOP')) { CampaignLog 'STOP acknowledged'; exit 85 }
            if ($rc -eq 73) { CampaignLog 'GPU lock held; refusing duplicate'; exit 73 }
            if ($rc -eq 0) { CampaignLog 'clean exit without DONE; inspection required'; exit 2 }
            if ($attempts -lt 3) {
                CampaignLog 'crash; backoff 120s; next attempt requires a checkpoint'
                Start-Sleep -Seconds 120
            }
        }
        CampaignLog 'maximum 3 attempts reached'; exit 1
    } finally {
        [void][CampaignAwake]::SetThreadExecutionState([uint32]2147483648)
    }
}

function Log([string]$m) {
    $line = "$(Get-Date -Format s) $m"
    Write-Output $line
    Add-Content -Path $supLog -Value $line -Encoding UTF8
}

function Get-Safety {
    $cfg = @{}
    foreach ($ln in Get-Content (Join-Path $root "configs\gpu_safety.yaml")) {
        if ($ln -match '^\s*([a-z_]+)\s*:\s*([0-9.]+)') { $cfg[$Matches[1]] = [double]$Matches[2] }
    }
    return $cfg
}

function Get-GpuTemp {
    try {
        $t = & nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>$null
        return [double]($t | Select-Object -First 1)
    } catch { return $null }
}

$safety = Get-Safety
$allArgs = $TrainArgs + $ExtraArgs
Log "supervisor start pid=$PID exp=$Experiment args=$($allArgs -join ' ')"
Log ("gpu safety (configs/gpu_safety.yaml): pause>={0} resume<={1} emergency>={2} cooldown<={3}C min {4}s max_stops={5}" -f `
    $safety.pause_c, $safety.resume_c, $safety.emergency_stop_c, $safety.supervisor_cooldown_c, `
    $safety.supervisor_min_cooldown_s, $safety.supervisor_max_emergency_stops)
# Block idle sleep for as long as this supervisor lives (no power-plan changes).
$awake = Join-Path $PSScriptRoot "keep_awake_while.ps1"
if (Test-Path $awake) {
    Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $awake, "-WatchPid", $PID) | Out-Null
    Log "keep-awake helper started (watching pid=$PID)"
}
$emergencies = 0
for ($i = 1; $i -le $MaxAttempts; $i++) {
    $ckpt = Join-Path $expDir "checkpoints\checkpoint_last.pt"
    $pre = Join-Path $expDir "checkpoints\checkpoint_preeval.pt"
    # preeval alone = epoch trained but died in validation -> resume at that eval
    $mode = if ((Test-Path $ckpt) -or (Test-Path $pre)) { "--resume" } else { "--new" }
    $out = Join-Path $root "experiments\real_s1\${Experiment}_attempt$i.out.log"
    $err = Join-Path $root "experiments\real_s1\${Experiment}_attempt$i.err.log"
    Log "attempt $i mode=$mode"
    $argList = @("scripts\real_s1_train.py", "--experiment", $Experiment, $mode) + $allArgs
    $p = Start-Process -FilePath $py -ArgumentList $argList -NoNewWindow -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    $null = $p.Handle  # cache the handle so ExitCode is populated after exit
    $p.Id | Out-File -Encoding ascii (Join-Path $root "experiments\real_s1\${Experiment}_train.pid")
    $p.WaitForExit()
    $rc = $p.ExitCode
    $done = (Test-Path (Join-Path $expDir "logs\training.log")) -and
        (Select-String -Path (Join-Path $expDir "logs\training.log") -Pattern "^DONE in" -Quiet)
    Log "attempt $i exit=$rc done=$done"
    if ($done) { Log "training complete"; exit 0 }
    if ($rc -eq 0) { Log "clean exit without DONE marker; stopping for inspection"; exit 2 }
    if ($rc -eq $ThermalExit) {
        $emergencies++
        Log "THERMAL EMERGENCY STOP #$emergencies (GPU reached the emergency limit or stayed hot too long)"
        if ($emergencies -ge $safety.supervisor_max_emergency_stops) {
            Log "too many emergency stops; leaving the run for inspection (resume manually)"; exit 4
        }
        $t0 = Get-Date
        while ($true) {
            Start-Sleep -Seconds 15
            $t = Get-GpuTemp
            $waited = ((Get-Date) - $t0).TotalSeconds
            if (($waited -ge $safety.supervisor_min_cooldown_s) -and ($null -ne $t) -and ($t -le $safety.supervisor_cooldown_c)) { break }
        }
        Log "cooled to $t C after $([int]$waited)s; resuming"
        continue
    }
    Start-Sleep -Seconds $CooldownS
}
Log "max attempts reached"
exit 1
