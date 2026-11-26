# Read-only Phase 0.9 live dashboard — never starts training or sends commands to the trainer.
param(
    [string]$ExpDir = "",
    [int]$IntervalSec = 5
)

$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $ExpDir) { $ExpDir = Join-Path $Root "experiments\ml_v2\sos_vv_baseline_seed42" }

function Read-NvTelemetry {
    $line = & nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm --format=csv,noheader,nounits 2>$null
    if (-not $line) { return $null }
    $p = $line -split ",\s*"
    if ($p.Count -lt 4) { return $null }
    [pscustomobject]@{
        TempC      = [double]$p[0]
        UtilPct    = [double]$p[1]
        MemUsedMiB = [double]$p[2]
        MemTotalMiB= [double]$p[3]
        PowerW     = if ($p.Count -gt 4) { [double]$p[4] } else { [double]::NaN }
        SmClockMHz = if ($p.Count -gt 5) { [double]$p[5] } else { [double]::NaN }
    }
}

function Get-CpuTempC {
    try {
        $t = Get-CimInstance MSAcpi_ThermalZoneTemperature -Namespace "root/wmi" -ErrorAction Stop | Select-Object -First 1
        if ($t) { return [math]::Round(($t.CurrentTemperature / 10.0) - 273.15, 1) }
    } catch {}
    return $null
}

function Read-JsonFile($path) {
    if (-not (Test-Path $path)) { return $null }
    try { return Get-Content $path -Raw | ConvertFrom-Json } catch { return $null }
}

function Get-ThermalState($thermalState, $latchPath, $lockPath) {
    if (Test-Path $latchPath) { return "EMERGENCY STOP" }
    if ($thermalState -and $thermalState.paused -eq $true) { return "PAUSED" }
    if (Test-Path $lockPath) { return "RUNNING" }
    $t = (Read-NvTelemetry).TempC
    if ($null -ne $t -and $t -le 80) { return "READY" }
    return "HOLD"
}

while ($true) {
    Clear-Host
    $nv = Read-NvTelemetry
    $thermal = Read-JsonFile (Join-Path $ExpDir "thermal_state.json")
    $history = Read-JsonFile (Join-Path $ExpDir "epoch_history.json")
    $result = Read-JsonFile (Join-Path $ExpDir "training_result.json")
    $latch = Join-Path $Root "artifacts\ml_v2\thermal_emergency_latch.json"
    $lock = Join-Path $ExpDir "training.lock"
    $lastEvent = $null
    $evPath = Join-Path $ExpDir "thermal_events.jsonl"
    if (Test-Path $evPath) {
        $lastEvent = Get-Content $evPath -Tail 1 -ErrorAction SilentlyContinue
    }

    $state = Get-ThermalState $thermal $latch $lock
    $epoch = $null
    $maxEp = 30
    $trainLoss = $valLoss = $dice = $prec = $rec = $null
    $bestEp = $null
    $ckptTs = $null
    if ($history -is [System.Array] -and $history.Count -gt 0) {
        $last = $history[-1]
        $epoch = $last.epoch
        $trainLoss = $last.train_loss
        $valLoss = $last.val_loss
        $dice = $last.val_dice
        $prec = $last.val_precision
        $rec = $last.val_recall
        $bestEp = ($history | Sort-Object { [double]$_.val_loss } | Select-Object -First 1).epoch
    }
    $ckpt = Join-Path $ExpDir "checkpoints\checkpoint_last.pt"
    if (Test-Path $ckpt) { $ckptTs = (Get-Item $ckpt).LastWriteTime.ToString("o") }

    Write-Host "MARINeX ML V2 Phase 0.9 — live monitor (read-only)" -ForegroundColor Cyan
    Write-Host ("{0:u}  refresh {1}s" -f (Get-Date), $IntervalSec)
    Write-Host ""
    if ($nv) {
        Write-Host ("GPU  {0}C  util {1}%  VRAM {2}/{3} MiB  power {4} W  SM {5} MHz" -f `
            $nv.TempC, $nv.UtilPct, $nv.MemUsedMiB, $nv.MemTotalMiB, $nv.PowerW, $nv.SmClockMHz)
    } else {
        Write-Host "GPU  telemetry unavailable"
    }
    $cpuT = Get-CpuTempC
    if ($null -ne $cpuT) { Write-Host "CPU  ${cpuT}C" }
    Write-Host "Thermal state: $state"
    Write-Host "Epoch: $epoch / $maxEp   train_loss: $trainLoss   val_loss: $valLoss"
    Write-Host "Dice: $dice   Prec: $prec   Recall: $rec   best_epoch(val_loss): $bestEp"
    Write-Host "checkpoint_last: $ckptTs"
    if ($lastEvent) { Write-Host "Last thermal event: $lastEvent" }
    if ($result -and $result.stop_reason) { Write-Host "Stop reason: $($result.stop_reason)" -ForegroundColor Yellow }
    Write-Host ""
    Write-Host "Paths: $ExpDir"
    Start-Sleep -Seconds $IntervalSec
}
