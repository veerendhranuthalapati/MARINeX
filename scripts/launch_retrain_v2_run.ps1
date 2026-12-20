# Launch one retrain v2 campaign run (v2_R*) via crash-resume supervisor.

param(

    [Parameter(Mandatory = $true)][string]$Run,

    [switch]$Foreground,

    [switch]$EnableEpochValSubset,
    [switch]$NoOptionC,  # deprecated alias for not enabling subset (default is full VAL)
    [switch]$Resume,
    [switch]$PrintCommand

)

$root = Split-Path $PSScriptRoot -Parent

Set-Location $root

if (-not $env:MARINEX_DATA_ROOT) {

    $env:MARINEX_DATA_ROOT = Join-Path $env:USERPROFILE "marinex_data"

}

$cfg = Join-Path $root "configs\training\retrain_v2.yaml"

$maxEp = 18

$patience = 6

if (Test-Path $cfg) {

    $p = Select-String -Path $cfg -Pattern 'early_stopping_patience:\s*(\d+)' | Select-Object -First 1

    if ($p) { $patience = [int]$p.Matches[0].Groups[1].Value }

}

$exp = "v2_$Run"

$hn = Join-Path $env:MARINEX_DATA_ROOT "processed\hard_negatives\real_s1_v1_lookalike_dark_v1.json"

if (-not (Test-Path $hn)) {

    Write-Error "hard-negative index missing: $hn"

    exit 1

}

$trainArgs = @(

    "--stop-after-epoch", "$maxEp",

    "--patience", "$patience",

    "--batch-size", "2", "--no-amp", "--crops", "4",

    "--eval-chunk-size", "4", "--eval-sync-every", "2", "--seed", "42",

    "--workers", "0",

    "--selection", "full_val",

    "--train-cooldown-ms", "250", "--eval-cooldown-ms", "500",

    "--worker-seed-fix",

    "--hard-negative-index", $hn,

    "--hard-negative-fraction", "0.5"

)

# Official model selection uses all 386 VAL scenes (real_s1_full_val_v1).
# Option C (120-scene epoch subset + full VAL on best only) is exploratory monitoring
# only — never the default for research checkpoint selection (Stage C).
$useSubset = $EnableEpochValSubset -and -not $NoOptionC
if ($useSubset) {

    $trainArgs += @(

        "--val-epoch-subset", "120",

        "--val-full-on-best"

    )

}

$extra = @()

switch ($Run) {

    "R0" {

        # a2 + worker-seed-fix only (RNG isolation vs R1–R3)

    }

    "R1" {
        $extra += @('--hardneg-blobs', (Join-Path $env:MARINEX_DATA_ROOT '_blob_feas\shortcut\blobs_oil_all.csv'),
                    '--hardneg-weight', '3', '--lookalike-weight', '2',
                    '--sampling-tables', (Join-Path $env:MARINEX_DATA_ROOT '_retrain_v2\r1_sampling_tables.json'))

    }

    "R2" {

        throw 'R2 blocked: scene normalization is not implemented in training. Refusing a mislabeled run.'

    }

    "R3" {

        throw 'R3 blocked: scene normalization is not implemented in training. Refusing a mislabeled run.'

    }

    default {

        Write-Error "Run $Run not in campaign R0–R3"

        exit 1

    }

}

$py = Join-Path $root '.venv312\Scripts\python.exe'
$expDir = Join-Path $root "experiments\real_s1\$exp"
$modeArgs = @()
if ($Resume) { $modeArgs = @('--resume', '--require-resume') }
if ($PrintCommand) {
    @($py, '-u', 'scripts\real_s1_train.py', '--experiment', $exp, '--campaign-v2') + $modeArgs + $trainArgs + $extra | ConvertTo-Json
    exit 0
}
if (-not $Resume -and ((Test-Path (Join-Path $expDir 'checkpoints\checkpoint_last.pt')) -or (Test-Path (Join-Path $expDir 'checkpoints\checkpoint_best.pt')) -or (Test-Path (Join-Path $expDir 'checkpoints\checkpoint_preeval.pt')))) {
    throw 'Experiment checkpoint already exists. Fresh launch refused; recovery requires -Resume.'
}
if ($Resume -and -not ((Test-Path (Join-Path $expDir 'checkpoints\checkpoint_last.pt')) -or (Test-Path (Join-Path $expDir 'checkpoints\checkpoint_preeval.pt')))) {
    throw 'Resume requested without a checkpoint.'
}
$trainArgs += $modeArgs
$logDir = Join-Path $env:MARINEX_DATA_ROOT "_retrain_v2"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$sup = Join-Path $root "scripts\run_real_s1_supervised.ps1"

if ($Foreground) {

    & $sup -Experiment $exp -TrainArgs $trainArgs -ExtraArgs $extra -CampaignV2

    exit $LASTEXITCODE

}

$wrapper = Join-Path $logDir "launch_$exp.ps1"

$body = @()

$body += "Set-Location '$($root -replace "'", "''")'"

$body += "`$env:MARINEX_DATA_ROOT = '$($env:MARINEX_DATA_ROOT -replace "'", "''")'"

$body += "& '$($sup -replace "'", "''")' -Experiment '$exp' -CampaignV2 -TrainArgs @("

foreach ($a in $trainArgs) { $body += "    '$($a -replace "'", "''")'," }

$body[-1] = $body[-1].TrimEnd(',')

$body += ") -ExtraArgs @("

foreach ($a in $extra) { $body += "    '$($a -replace "'", "''")'," }

if ($extra.Count -eq 0) {
    $body += ")"
} else {
    $body[-1] = $body[-1].TrimEnd(',')
    $body += ")"
}

$body | Set-Content $wrapper -Encoding UTF8

$out = Join-Path $logDir "${exp}_supervisor_launch.log"

$err = Join-Path $logDir "${exp}_supervisor_launch.err.log"

$pidFile = Join-Path $logDir "${exp}_supervisor_outer.pid"
$specFile = Join-Path $logDir "launch_${exp}.json"
@{command=@('powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',$wrapper); log=$out; pid_file=$pidFile} | ConvertTo-Json -Depth 5 | Set-Content $specFile -Encoding UTF8
& $py (Join-Path $root 'scripts\retrain_v2_process.py') spawn --spec $specFile
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output "launched $exp supervisor pid=$(Get-Content $pidFile) max_epochs=$maxEp patience=$patience optionC=$(-not $NoOptionC)"
