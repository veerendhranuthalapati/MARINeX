# One-shot launcher for A2 pilot (approved 2026-11-05).
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:MARINEX_DATA_ROOT = "C:\Users\veere\marinex_data"
& (Join-Path $root "scripts\run_real_s1_supervised.ps1") `
    -Experiment "20261105_a2_hardneg_seed42" `
    -ExtraArgs @(
        "--stop-after-epoch", "12",
        "--hard-negative-index", "C:\Users\veere\marinex_data\processed\hard_negatives\real_s1_v1_lookalike_dark_v1.json",
        "--hard-negative-fraction", "0.5"
    )
