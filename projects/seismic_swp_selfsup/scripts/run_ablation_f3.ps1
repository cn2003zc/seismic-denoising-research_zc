Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# F3 post-stack field ablation. Data processing is not done here.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\field_consistent_denoiser\data\f3\inlines"
$Seed = 42
$Epochs = 50
$Variants = @("full", "plain_resunet", "no_haar", "no_ssm")

if (-not (Test-Path $DataRoot)) { throw "Missing F3 inlines: $DataRoot" }

Push-Location $ProjectRoot
foreach ($Variant in $Variants) {
  $RunDir = Join-Path $ProjectRoot "work\runs\f3_ablation_${Variant}_seed$Seed"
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
    --dt 0.004 `
    --dx 25.0 `
    --fmin 4.0 `
    --fmax 45.0 `
    --vmax 1200.0 `
    --lambda-fk-suppress 0.03 `
    --lambda-fk-preserve 0.08 `
    --lambda-phase 0.08 `
    --lambda-structure 0.08 `
    --lambda-residual-guard 0.08 `
    --seed $Seed
}

# Loss ablations for the full model.
$LossAblations = @(
  @{Name="no_phase"; Phase="0.0"; Guard="0.08"; Preserve="0.08"; Suppress="0.03"},
  @{Name="no_guard"; Phase="0.08"; Guard="0.0"; Preserve="0.08"; Suppress="0.03"},
  @{Name="no_fk_suppress"; Phase="0.08"; Guard="0.08"; Preserve="0.08"; Suppress="0.0"}
)
foreach ($Abl in $LossAblations) {
  $RunDir = Join-Path $ProjectRoot ("work\runs\f3_ablation_" + $Abl["Name"] + "_seed$Seed")
  conda run -n d2l python -m src.seismic_swp.train_selfsup `
    --data-root $DataRoot `
    --run-dir $RunDir `
    --epochs $Epochs `
    --batch-size 4 `
    --base-ch 24 `
    --model-variant full `
    --patch-t 256 `
    --patch-x 128 `
    --stride-t 128 `
    --stride-x 64 `
    --dt 0.004 `
    --dx 25.0 `
    --fmin 4.0 `
    --fmax 45.0 `
    --vmax 1200.0 `
    --lambda-fk-suppress $($Abl["Suppress"]) `
    --lambda-fk-preserve $($Abl["Preserve"]) `
    --lambda-phase $($Abl["Phase"]) `
    --lambda-structure 0.08 `
    --lambda-residual-guard $($Abl["Guard"]) `
    --seed $Seed
}
Pop-Location
