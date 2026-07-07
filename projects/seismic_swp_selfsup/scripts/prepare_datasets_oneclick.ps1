param(
  [ValidateSet("Check", "Smoke", "Full")]
  [string]$Mode = "Smoke",

  [string]$DownloadsDir = "C:\Users\10403\Downloads",
  [string]$DatasetRoot = "D:\datasets",
  [string]$CondaEnv = "d2l",
  [string]$MarmousiClean = "D:\field_consistent_denoiser\data\marmousi\clean_seismic.npy",

  [switch]$IncludeForge3D,
  [switch]$ForceCopy
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# === Support ===
# One-click dataset preparation orchestrator.
#
# Mode:
#   Check: copy downloaded archives and write assessment reports only.
#   Smoke: Check + small Utah FORGE conversion + small Marmousi synthetic split if clean exists.
#   Full:  Check + full Utah FORGE 2D conversion + full Marmousi synthetic split if clean exists.
#
# This script intentionally does not train models.
# 中文说明：
# 这个脚本只负责“把已经下载好的数据整理成后续训练能读的格式”，不负责训练模型。
# 今天如果只做代码和实验方案，可以先运行 -Mode Check 或暂时不运行，等数据处理阶段再执行 Smoke/Full。
# 参数说明：
#   Mode: Check 只检查和复制；Smoke 小规模跑通流程；Full 才做完整转换。
#   DownloadsDir: 默认从浏览器下载目录读取压缩包，避免脚本自动联网下载导致不可控失败。
#   DatasetRoot: 所有处理后的数据统一放在 D:\datasets，训练命令直接引用这里的 processed 目录。
#   MarmousiClean: 如果已有 Marmousi clean numpy，就能直接生成 supervised synthetic ground-roll 数据。
#   IncludeForge3D: 3D FORGE 数据体量较大，默认不处理；需要时显式打开。
#   ForceCopy: 默认不重复覆盖已复制文件，防止误删/误覆盖下载结果。

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$UtahRaw = Join-Path $DatasetRoot "utah_forge\raw"
$UtahExtracted = Join-Path $DatasetRoot "utah_forge\extracted"
$UtahProcessed = Join-Path $DatasetRoot "utah_forge\processed_npy"
$MarmousiRaw = Join-Path $DatasetRoot "marmousi\raw"
$MarmousiProcessed = Join-Path $DatasetRoot "marmousi"
$WorkDir = Join-Path $ProjectRoot "work"
$ReportDir = Join-Path $WorkDir "dataset_reports"

function New-DirIfMissing {
  param([string]$Path)
  # PowerShell 的 -Force 可以在目录已存在时静默通过，适合可重复执行的数据准备脚本。
  New-Item -ItemType Directory -Force -Path $Path | Out-Null
}

function Copy-ArchiveIfPresent {
  param(
    [string]$Name,
    [string]$DestinationDir,
    [bool]$Required = $true
  )
  $Source = Join-Path $DownloadsDir $Name
  $Destination = Join-Path $DestinationDir $Name
  if (-not (Test-Path -LiteralPath $Source)) {
    if ($Required) {
      # 必需文件缺失直接报错，避免后续转换阶段才发现根因。
      throw "Missing required download: $Source"
    }
    Write-Host "[skip] optional file not found: $Source"
    return
  }
  New-DirIfMissing $DestinationDir
  if ((Test-Path -LiteralPath $Destination) -and (-not $ForceCopy)) {
    # 已存在则跳过，保证脚本可以多次运行，不会重复复制大压缩包。
    Write-Host "[skip] already copied: $Destination"
    return
  }
  Copy-Item -LiteralPath $Source -Destination $Destination -Force:$ForceCopy
  Write-Host "[copy] $Source -> $Destination"
}

function Invoke-CondaPython {
  param([string[]]$PyArgs)
  # 统一通过 conda d2l 环境调用 Python，和用户已有依赖环境保持一致。
  Write-Host "[run] conda run -n $CondaEnv python $($PyArgs -join ' ')"
  & conda run -n $CondaEnv python $PyArgs
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed: python $($PyArgs -join ' ')"
  }
}

function Write-StatusJson {
  param([string]$Path)
  # 记录本次数据准备的输入路径和模式，后续写实验记录时可以追溯。
  $status = [ordered]@{
    mode = $Mode
    downloads_dir = $DownloadsDir
    dataset_root = $DatasetRoot
    utah_raw = $UtahRaw
    utah_processed = $UtahProcessed
    marmousi_clean = $MarmousiClean
    include_forge_3d = [bool]$IncludeForge3D
    timestamp = (Get-Date).ToString("s")
  }
  $status | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 -Path $Path
}

Push-Location $ProjectRoot
try {
  New-DirIfMissing $UtahRaw
  New-DirIfMissing $UtahExtracted
  New-DirIfMissing $UtahProcessed
  New-DirIfMissing $MarmousiRaw
  New-DirIfMissing $ReportDir

  Write-Host "== Step 1/5: copy downloaded archives =="
  # Utah FORGE 2D 是当前项目推荐的真实野外主数据来源；Navigation/Velocity 先保留用于后续检查。
  Copy-ArchiveIfPresent "2D-and-3D-Files-List.xls" $UtahRaw
  Copy-ArchiveIfPresent "2D_seismic_data.zip" $UtahRaw
  Copy-ArchiveIfPresent "Navigation.zip" $UtahRaw
  Copy-ArchiveIfPresent "Velocity.zip" $UtahRaw
  Copy-ArchiveIfPresent "1-300c.zip" $UtahRaw $false
  Copy-ArchiveIfPresent "elastic-marmousi-model.tar.gz" $MarmousiRaw $false

  Write-Host "== Step 2/5: assess available sources =="
  # assess 阶段只生成报告，不做训练；用于确认下载内容、格式和可用文件数量。
  Invoke-CondaPython -PyArgs @(
    "scripts\assess_forge_sources.py",
    "--raw-dir", $UtahRaw,
    "--extracted-dir", $UtahExtracted,
    "--out-json", (Join-Path $ReportDir "forge_assessment.json")
  )
  Invoke-CondaPython -PyArgs @(
    "scripts\assess_f3_sources.py",
    "--out-json", (Join-Path $ReportDir "f3_assessment.json")
  )

  if ($Mode -eq "Check") {
    # Check 模式到这里结束，适合“确认数据都在不在”的第一步。
    Write-StatusJson (Join-Path $ReportDir "oneclick_status.json")
    Write-Host "Mode=Check finished. No SEG-Y extraction/conversion was run."
    return
  }

  Write-Host "== Step 3/5: prepare Utah FORGE 2D =="
  if ($Mode -eq "Smoke") {
    # Smoke 只转换少量文件和少量 trace，用来验证 SEG-Y 读取、npy 输出和训练 dataloader 能否跑通。
    Invoke-CondaPython -PyArgs @(
      "scripts\prepare_forge_2d.py",
      "--zip", (Join-Path $UtahRaw "2D_seismic_data.zip"),
      "--extract-dir", (Join-Path $UtahExtracted "2d"),
      "--out-dir", (Join-Path $UtahProcessed "2d_smoke"),
      "--max-files", "2",
      "--max-traces", "512"
    )
  } else {
    # Full 模式才转换完整 2D 数据，耗时和磁盘占用都会明显增加。
    Invoke-CondaPython -PyArgs @(
      "scripts\prepare_forge_2d.py",
      "--zip", (Join-Path $UtahRaw "2D_seismic_data.zip"),
      "--extract-dir", (Join-Path $UtahExtracted "2d"),
      "--out-dir", (Join-Path $UtahProcessed "2d")
    )
  }

  Write-Host "== Step 4/5: optionally prepare Utah FORGE 3D correlated subset =="
  if ($IncludeForge3D) {
    # 3D shot gather 可作为扩展实验，不建议一开始就作为主实验，避免数据处理成本压过模型验证。
    $Forge3DOut = if ($Mode -eq "Smoke") {
      Join-Path $UtahProcessed "3d_correlated_1_300_smoke"
    } else {
      Join-Path $UtahProcessed "3d_correlated_1_300"
    }
    $MaxFiles = if ($Mode -eq "Smoke") { "3" } else { "20" }
    Invoke-CondaPython -PyArgs @(
      "scripts\prepare_forge_3d_shots.py",
      "--zip", (Join-Path $UtahRaw "1-300c.zip"),
      "--extract-dir", (Join-Path $UtahExtracted "3d_correlated_1_300"),
      "--out-dir", $Forge3DOut,
      "--max-files", $MaxFiles
    )
  } else {
    Write-Host "[skip] Utah FORGE 3D correlated subset. Use -IncludeForge3D to enable."
  }

  Write-Host "== Step 5/5: prepare Marmousi synthetic ground roll if clean section exists =="
  if (Test-Path -LiteralPath $MarmousiClean) {
    if ($Mode -eq "Smoke") {
      # 合成数据 smoke 版用于快速检查 supervised 训练脚本和指标保存是否正常。
      Invoke-CondaPython -PyArgs @(
        "scripts\prepare_marmousi_ground_roll.py",
        "--clean", $MarmousiClean,
        "--out-dir", (Join-Path $MarmousiProcessed "synthetic_ground_roll_smoke"),
        "--patch-t", "256",
        "--patch-x", "128",
        "--stride-t", "256",
        "--stride-x", "128",
        "--seed", "42",
        "--amplitude", "0.8"
      )
    } else {
      # Full 版合成数据用于监督上界和结构消融，不替代真实 FORGE 主实验。
      Invoke-CondaPython -PyArgs @(
        "scripts\prepare_marmousi_ground_roll.py",
        "--clean", $MarmousiClean,
        "--out-dir", (Join-Path $MarmousiProcessed "synthetic_ground_roll"),
        "--patch-t", "256",
        "--patch-x", "128",
        "--stride-t", "128",
        "--stride-x", "64",
        "--seed", "42",
        "--amplitude", "0.8"
      )
    }
  } else {
    # Marmousi 下载包不一定直接包含 clean section npy；缺失时先跳过，不影响 FORGE 自监督主线。
    Write-Host "[skip] Marmousi clean section not found: $MarmousiClean"
    Write-Host "       The downloaded elastic-marmousi-model.tar.gz still needs a separate clean-section extraction step."
  }

  Write-StatusJson (Join-Path $ReportDir "oneclick_status.json")
  Write-Host "Dataset preparation finished. Reports are under $ReportDir"
} finally {
  Pop-Location
}

