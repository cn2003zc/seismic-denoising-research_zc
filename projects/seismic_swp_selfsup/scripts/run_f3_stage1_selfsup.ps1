Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# Stage 1: self-supervised F3 field experiment.
#
# Important: F3 Demo 2023 is post-stack 3D field seismic, not raw shot-gather
# ground-roll data. Therefore f-k suppression is intentionally conservative.
# The scientific claim should be "field self-supervised denoising and weak
# reflection preservation", not strict ground-roll attenuation.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\field_consistent_denoiser\data\f3\inlines"
$Seeds = @(42, 43, 44)

if (-not (Test-Path $DataRoot)) {
    throw "F3 inline directory not found: $DataRoot"
}

Push-Location $ProjectRoot
conda run -n d2l python scripts\assess_f3_sources.py --out-json work\f3_assessment.json

foreach ($Seed in $Seeds) {
    $RunDir = Join-Path $ProjectRoot "work\runs\f3_stage1_selfsup_seed$Seed"
    conda run -n d2l python -m src.seismic_swp.train_selfsup `
      --data-root $DataRoot `
      --run-dir $RunDir `
      --epochs 50 `
      --batch-size 4 `
      --base-ch 24 `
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

Pop-Location

