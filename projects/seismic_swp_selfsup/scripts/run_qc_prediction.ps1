param(
  [Parameter(Mandatory=$true)][string]$Input,
  [Parameter(Mandatory=$true)][string]$Clean,
  [Parameter(Mandatory=$true)][string]$Residual,
  [Parameter(Mandatory=$true)][string]$OutDir,
  [double]$Dt = 0.004,
  [double]$Dx = 25.0,
  [double]$Fmin = 4.0,
  [double]$Fmax = 45.0,
  [double]$Vmax = 1200.0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Support ===
# Generic QC wrapper for any input/clean/residual numpy arrays.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
conda run -n d2l python -m src.seismic_swp.visualize_qc `
  --input $Input `
  --clean $Clean `
  --residual $Residual `
  --out-dir $OutDir

conda run -n d2l python -m src.seismic_swp.evaluate_predictions `
  --input $Input `
  --clean $Clean `
  --residual $Residual `
  --out-json (Join-Path $OutDir "metrics.json") `
  --dt $Dt `
  --dx $Dx `
  --fmin $Fmin `
  --fmax $Fmax `
  --vmax $Vmax
Pop-Location

