Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Core experiment launcher ===
# Stage 3: few-shot Reptile initialization on F3 inlines.
# Run only after Stage 1 establishes that the self-supervised objective is sane.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = "D:\field_consistent_denoiser\data\f3\inlines"
$Seeds = @(42, 43, 44)

if (-not (Test-Path $DataRoot)) {
    throw "F3 inline directory not found: $DataRoot"
}

Push-Location $ProjectRoot

foreach ($Seed in $Seeds) {
    $RunDir = Join-Path $ProjectRoot "work\runs\f3_stage3_reptile_seed$Seed"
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

