Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# Utah FORGE self-supervised main experiment for an RTX 3080 Ti class GPU.
# Processed Utah FORGE 2D gathers have dt=0.001s; keep this aligned with the f-k loss.
# Conservative defaults: batch-size 2 and gradient checkpointing enabled.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\datasets\utah_forge\processed_npy\2d"
$Seeds = @(42, 43, 44)
$Epochs = 50

if (-not (Test-Path $DataRoot)) {
  throw "Missing FORGE processed npy data. Run scripts\prepare_forge_2d.py first."
}

Push-Location $ProjectRoot
foreach ($Seed in $Seeds) {
  $RunDir = Join-Path $ProjectRoot "work\runs\forge_stage1_selfsup_3080ti_seed$Seed"
  conda run -n d2l python -m src.seismic_swp.train_selfsup `
    --data-root $DataRoot `
    --run-dir $RunDir `
    --epochs $Epochs `
    --batch-size 2 `
    --base-ch 24 `
    --model-variant full `
    --patch-t 256 `
    --patch-x 128 `
    --stride-t 128 `
    --stride-x 64 `
    --dt 0.001 `
    --dx 25.0 `
    --fmin 4.0 `
    --fmax 45.0 `
    --vmax 1200.0 `
    --use-checkpoint `
    --seed $Seed
}
Pop-Location
