Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# Few-shot Reptile on processed Utah FORGE 2D data.
# Processed Utah FORGE 2D gathers have dt=0.001s; keep this aligned with the f-k loss.
# Data preparation is intentionally not performed here.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\datasets\utah_forge\processed_npy\2d"
$Seeds = @(42, 43, 44)

if (-not (Test-Path $DataRoot)) {
  throw "Missing FORGE processed npy data. Run scripts\prepare_forge_2d.py later after downloading data."
}

Push-Location $ProjectRoot
foreach ($Seed in $Seeds) {
  $RunDir = Join-Path $ProjectRoot "work\runs\forge_stage3_reptile_seed$Seed"
  conda run -n d2l python -m src.seismic_swp.train_reptile `
    --data-root $DataRoot `
    --run-dir $RunDir `
    --meta-steps 300 `
    --inner-steps 1 `
    --k-support 2 `
    --k-query 2 `
    --base-ch 24 `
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
