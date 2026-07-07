Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# F3 post-stack supplemental experiment for an RTX 3080 Ti class GPU.
# F3 is not a raw ground-roll benchmark; use only as field denoising supplement.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\field_consistent_denoiser\data\f3\inlines"
$Seeds = @(42, 43, 44)
$Epochs = 50

if (-not (Test-Path $DataRoot)) {
  throw "F3 inline directory not found: $DataRoot"
}

Push-Location $ProjectRoot
conda run -n d2l python scripts\assess_f3_sources.py --out-json work\f3_assessment.json

foreach ($Seed in $Seeds) {
  $RunDir = Join-Path $ProjectRoot "work\runs\f3_stage1_selfsup_3080ti_seed$Seed"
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
    --use-checkpoint `
    --seed $Seed
}
Pop-Location
