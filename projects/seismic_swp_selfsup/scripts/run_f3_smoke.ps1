Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Support ===
# Minimal F3 smoke test. This verifies the existing preprocessed F3 inlines can
# drive the current self-supervised training loop. It is not a paper result.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\field_consistent_denoiser\data\f3\inlines"
$RunDir = Join-Path $ProjectRoot "work\runs\f3_smoke_seed42"

if (-not (Test-Path $DataRoot)) {
    throw "F3 inline directory not found: $DataRoot"
}

Push-Location $ProjectRoot
conda run -n d2l python scripts\assess_f3_sources.py --out-json work\f3_assessment.json

conda run -n d2l python -m src.seismic_swp.train_selfsup `
  --data-root $DataRoot `
  --run-dir $RunDir `
  --epochs 1 `
  --batch-size 2 `
  --base-ch 8 `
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
  --seed 42

conda run -n d2l python -m src.seismic_swp.predict `
  --checkpoint (Join-Path $RunDir "best.pt") `
  --input (Join-Path $DataRoot "inline_0153.npy") `
  --out-dir (Join-Path $ProjectRoot "work\predictions\f3_inline_0153_smoke")

Pop-Location

