# Crash-resume supervisor for REAL_S1 training on this host.
# The host has a documented native-AV instability (docs/REAL_S1_CUDA_STABILITY_REPORT.md);
# each training attempt resumes from checkpoints/checkpoint_last.pt (per-epoch, atomic).
# No metrics are produced here; all numbers come from scripts/real_s1_train.py.
param(
    [string]$Experiment = "full_20261105_slow_seed42",
    [int]$MaxAttempts = 200,
    [int]$CooldownS = 60,
    # "Slow" thermal-safe pacing: pause while GPU >= 88 C until <= 80 C, plus
    # short sleeps after each optimizer step / eval chunk. Pacing only.
    [string[]]$TrainArgs = @(
        "--epochs", "30", "--batch-size", "2", "--no-amp", "--crops", "4",
        "--val-max-scenes", "48", "--cuda-diagnostics",
        "--eval-chunk-size", "4", "--eval-sync-every", "2", "--seed", "42",
        "--train-cooldown-ms", "100", "--eval-cooldown-ms", "200",
        "--thermal-pause-c", "88", "--thermal-resume-c", "80"
    )
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$py = Join-Path $root ".venv312\Scripts\python.exe"
$expDir = Join-Path $root "experiments\real_s1\$Experiment"
$supLog = Join-Path $root "experiments\real_s1\${Experiment}_supervisor.log"
$env:PYTHONFAULTHANDLER = "1"

function Log([string]$m) {
    $line = "$(Get-Date -Format s) $m"
    Write-Output $line
    Add-Content -Path $supLog -Value $line -Encoding UTF8
}

Log "supervisor start pid=$PID exp=$Experiment args=$($TrainArgs -join ' ')"
# Block idle sleep for as long as this supervisor lives (no power-plan changes).
$awake = Join-Path $PSScriptRoot "keep_awake_while.ps1"
if (Test-Path $awake) {
    Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $awake, "-WatchPid", $PID) | Out-Null
    Log "keep-awake helper started (watching pid=$PID)"
}
for ($i = 1; $i -le $MaxAttempts; $i++) {
    $ckpt = Join-Path $expDir "checkpoints\checkpoint_last.pt"
    $pre = Join-Path $expDir "checkpoints\checkpoint_preeval.pt"
    # preeval alone = epoch trained but died in validation -> resume at that eval
    $mode = if ((Test-Path $ckpt) -or (Test-Path $pre)) { "--resume" } else { "--new" }
    $out = Join-Path $root "experiments\real_s1\${Experiment}_attempt$i.out.log"
    $err = Join-Path $root "experiments\real_s1\${Experiment}_attempt$i.err.log"
    Log "attempt $i mode=$mode"
    $argList = @("scripts\real_s1_train.py", "--experiment", $Experiment, $mode) + $TrainArgs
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
    Start-Sleep -Seconds $CooldownS
}
Log "max attempts reached"
exit 1
