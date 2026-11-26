# Controlled A4: source-mask weighting (69.91) versus measured crop weighting (26.1).
# This is an experiment, not a claim of improved metrics. TEST stays locked.
param(
    [string]$Experiment = ("a4_cropweight_" + (Get-Date -Format "yyyyMMdd_HHmmss") + "_seed42"),
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not $env:MARINEX_DATA_ROOT) {
    $env:MARINEX_DATA_ROOT = Join-Path $HOME "marinex_data"
}
if (-not (Test-Path -LiteralPath $env:MARINEX_DATA_ROOT -PathType Container)) {
    throw "Real data root does not exist: $env:MARINEX_DATA_ROOT"
}
if (Test-Path -LiteralPath (Join-Path $root "experiments/real_s1/$Experiment")) {
    throw "Use a fresh experiment name; existing results must be preserved."
}
$extra = @(
    "--pos-weight", "26.1",
    "--selection", "full_val",
    "--dice-mode", "per_sample",
    "--hard-negative-fraction", "0",
    "--patience", "6"
)
# Keep the 30-epoch cosine schedule, original sampler and batch size unchanged.
# Central GPU limits and workers=0 are inherited from the supervisor.
Write-Output "Experiment: $Experiment; data: $env:MARINEX_DATA_ROOT"
Write-Output "Only learning change versus baseline: pos_weight=26.1. Full VAL selection."
if ($DryRun) { Write-Output ($extra -join " "); return }
& (Join-Path $PSScriptRoot "run_real_s1_supervised.ps1") `
    -Experiment $Experiment -MaxAttempts 3 -ExtraArgs $extra
exit $LASTEXITCODE
