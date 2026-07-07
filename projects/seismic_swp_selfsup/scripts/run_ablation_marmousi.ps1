Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# Marmousi supervised ablation. Assumes prepare_marmousi_ground_roll.py has been run.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\datasets\marmousi\synthetic_ground_roll"
$Seed = 42
$Epochs = 50
$Variants = @("full", "plain_resunet", "no_haar", "no_ssm")

if (-not (Test-Path (Join-Path $DataRoot "train"))) {
  throw "Missing Marmousi synthetic data. Run scripts\prepare_marmousi_ground_roll.py later after confirming data."
}

Push-Location $ProjectRoot
foreach ($Variant in $Variants) {
  $RunDir = Join-Path $ProjectRoot "work\runs\marmousi_ablation_${Variant}_seed$Seed"
  conda run -n d2l python -m src.seismic_swp.train_supervised `
    --data-root $DataRoot `
    --run-dir $RunDir `
    --epochs $Epochs `
    --batch-size 4 `
    --base-ch 24 `
    --model-variant $Variant `
    --seed $Seed
}
Pop-Location

