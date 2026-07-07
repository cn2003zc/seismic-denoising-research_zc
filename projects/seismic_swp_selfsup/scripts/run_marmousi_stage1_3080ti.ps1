Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# Marmousi supervised main experiment for an RTX 3080 Ti class GPU.
# Conservative defaults: batch-size 2, base-ch 24, patch size fixed by prepared data.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\datasets\marmousi\synthetic_ground_roll"
$Seeds = @(42, 43, 44)
$Epochs = 50

if (-not (Test-Path (Join-Path $DataRoot "train"))) {
  throw "Missing Marmousi synthetic data. Run scripts\prepare_marmousi_ground_roll.py first."
}

Push-Location $ProjectRoot
foreach ($Seed in $Seeds) {
  $RunDir = Join-Path $ProjectRoot "work\runs\marmousi_stage1_full_3080ti_seed$Seed"
  conda run -n d2l python -m src.seismic_swp.train_supervised `
    --data-root $DataRoot `
    --run-dir $RunDir `
    --epochs $Epochs `
    --batch-size 2 `
    --base-ch 24 `
    --model-variant full `
    --seed $Seed
}
Pop-Location
