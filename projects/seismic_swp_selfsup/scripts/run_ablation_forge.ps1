Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# Utah FORGE self-supervised ablation. Assumes prepare_forge_2d.py has been run.
# Processed Utah FORGE 2D gathers have dt=0.001s; keep this aligned with the f-k loss.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\datasets\utah_forge\processed_npy\2d"
$Seed = 42
$Epochs = 50
$Variants = @("full", "plain_resunet", "no_haar", "no_ssm")

if (-not (Test-Path $DataRoot)) {
  throw "Missing FORGE processed npy data. Run scripts\prepare_forge_2d.py later after downloading data."
}

Push-Location $ProjectRoot
foreach ($Variant in $Variants) {
  $RunDir = Join-Path $ProjectRoot "work\runs\forge_ablation_${Variant}_seed$Seed"
  conda run -n d2l python -m src.seismic_swp.train_selfsup `
    --data-root $DataRoot `
    --run-dir $RunDir `
    --epochs $Epochs `
    --batch-size 4 `
    --base-ch 24 `
    --model-variant $Variant `
    --patch-t 256 `
    --patch-x 128 `
    --stride-t 128 `
    --stride-x 64 `
    --dt 0.001 `
    --dx 25.0 `
    --fmin 4.0 `
    --fmax 45.0 `
    --vmax 1200.0 `
    --seed $Seed
}
Pop-Location
