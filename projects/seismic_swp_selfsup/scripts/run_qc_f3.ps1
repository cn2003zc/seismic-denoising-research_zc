Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Support ===
# Generate QC figures and metrics for the existing F3 smoke prediction.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Input = "D:\field_consistent_denoiser\data\f3\inlines\inline_0153.npy"
$PredDir = Join-Path $ProjectRoot "work\predictions\f3_inline_0153_smoke"
$OutDir = Join-Path $ProjectRoot "work\qc\f3_inline_0153_smoke"

Push-Location $ProjectRoot
conda run -n d2l python -m src.seismic_swp.visualize_qc `
  --input $Input `
  --clean (Join-Path $PredDir "inline_0153_clean.npy") `
  --residual (Join-Path $PredDir "inline_0153_residual.npy") `
  --out-dir $OutDir

conda run -n d2l python -m src.seismic_swp.evaluate_predictions `
  --input $Input `
  --clean (Join-Path $PredDir "inline_0153_clean.npy") `
  --residual (Join-Path $PredDir "inline_0153_residual.npy") `
  --out-json (Join-Path $OutDir "metrics.json") `
  --dt 0.004 `
  --dx 25.0 `
  --fmin 4.0 `
  --fmax 45.0 `
  --vmax 1200.0
Pop-Location

