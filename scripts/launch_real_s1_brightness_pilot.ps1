# A5: only learning change from the original baseline is TRAIN brightness augmentation.
param([string]$Experiment = 'a5_brightness_20261107_seed42', [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not $env:MARINEX_DATA_ROOT) { $env:MARINEX_DATA_ROOT = Join-Path $HOME 'marinex_data' }
if (-not (Test-Path -LiteralPath $env:MARINEX_DATA_ROOT)) { throw 'Data root missing' }
if (Test-Path -LiteralPath (Join-Path $root "experiments/real_s1/$Experiment")) { throw 'Use a fresh experiment name' }
$extra = @('--brightness-db','3','--selection','full_val','--dice-mode','per_sample','--hard-negative-fraction','0','--stop-after-epoch','6','--patience','0')
# Retain 30-epoch cosine schedule. Six epochs bound this pilot, not a final comparison.
if ($DryRun) { Write-Output ($extra -join ' '); return }
& (Join-Path $PSScriptRoot 'run_real_s1_supervised.ps1') -Experiment $Experiment -MaxAttempts 3 -ExtraArgs $extra
exit $LASTEXITCODE
