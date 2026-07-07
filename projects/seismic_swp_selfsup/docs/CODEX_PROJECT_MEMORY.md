# Codex Project Memory: seismic_swp_selfsup

本文档记录当前 Codex 对 `D:\seismic_swp_selfsup` 的项目理解，供后续继续实验、写提示词、交接 agent 时使用。它不是论文结论稿，也不是实验结果证明。

## 1. 项目定位

本项目是当前主项目，主题是：

```text
自监督地震面波 / ground-roll attenuation 与深层弱反射保护。
```

核心目标不是堆叠 CV/NLP 模块，而是把模型结构和 loss 约束解释为对地震数据痛点的领域化响应：

```text
面波通常低频、低视速度、横向强相干；
深层弱反射也可能低频、弱能量、连续性差；
因此不能简单低频滤波，也不能只追求视觉上更干净。
```

当前论文故事应围绕：

```text
多频带表示 + 方向化长程建模 + 相位/结构保护 + residual guard
```

而不是写成：

```text
为了提高指标，引入 Haar / Mamba-like SSM / phase loss。
```

## 2. 方法理解

模型主体是 ResUNet-like 编码器-解码器，输入为带 mask 的地震 patch：

```text
输入 noisy/masked seismic patch [B, 2, T, N]
  -> stem convolution
  -> Haar wavelet downsampling
  -> time-axis + trace-axis directional SSM scan
  -> Haar wavelet downsampling
  -> bottleneck directional SSM
  -> decoder with skip connections
  -> residual prediction
  -> clean = observed - predicted_residual
```

模块含义：

```text
Haar wavelet:
  作为多频带下采样，帮助处理面波和反射频带重叠问题。

Directional SSM / Mamba-like scan:
  沿时间轴建模波形延续，沿横向道集建模同相轴连续性。

Residual output:
  预测要去掉的噪声/面波残差，而不是直接生成 clean。

Skip / residual connection:
  复杂模块可能带来优化困难和过平滑，残差连接能保留低层波形细节并稳定梯度。
```

自监督 loss 的物理含义：

```text
mask reconstruction:
  提供无标签训练信号。

f-k suppress / preserve:
  压制低视速度面波区域，同时保护非面波区域。

Hilbert phase:
  约束波形相位，避免深层弱反射相位被破坏。

structure continuity:
  保护局部时间/空间梯度与同相轴结构。

residual guard:
  防止 residual 把有效反射也吸走。
```

## 3. 数据集理解

当前数据定位：

```text
Utah FORGE 2D shot gathers:
  主真实数据集。
  用于自监督主实验和真实炮集 QC。

Marmousi synthetic ground roll:
  有 clean reference 的合成数据。
  用于 supervised 上界、sanity check 和模型消融辅助验证。

F3 Demo 2023:
  post-stack field denoising / weak-reflection preservation 补充实验。
  不能作为主 ground-roll benchmark。
```

已处理数据状态：

```text
Utah FORGE 2D:
  目录: D:\datasets\utah_forge\processed_npy\2d
  .npy 文件数: 333
  形状分布:
    166 个 (4001, 167)
    166 个 (16001, 167)
    1 个 (16001, 6), 即 Pilot_Auxes.npy
  dt = 0.001 s
  注意: 所有 FORGE 训练、预测、QC、f-k 指标必须使用 --dt 0.001。
  Pilot_Auxes.npy 道数太少，小于 patch_x=128，Dataset 默认会跳过。

Marmousi synthetic ground roll:
  目录: D:\datasets\marmousi\synthetic_ground_roll
  train=35, val=7, test=7
  patch = 256 x 128
  dt = 0.004 s
```

数据量判断：

```text
FORGE:
  当前不是只有 333 个训练样本。
  Dataset 滑窗后约 train=20482 patches, val=5082 patches。
  patch 数够做第一版主实验和消融。
  但独立炮集/工区多样性不如上千炮数据，投稿前最好考虑扩展到 FORGE 3D correlated subset 或更多真实 shot gathers。

Marmousi:
  当前 train=35 偏小，只能作为 supervised 上界 / sanity check / 辅助消融。
  不适合单独支撑强论文结论。
```

## 4. 当前可用入口

环境：

```powershell
Set-Location D:\seismic_swp_selfsup
$env:PYTHONIOENCODING='utf-8'
conda run -n d2l python --version
```

已轻量验证过：

```powershell
conda run -n d2l python -m compileall -q src scripts
conda run -n d2l python -m src.seismic_swp.train_selfsup --help
conda run -n d2l python -m src.seismic_swp.train_supervised --help
conda run -n d2l python -m src.seismic_swp.train_reptile --help
```

注意：

```text
不要并行运行多个 conda run。
Windows 下 conda 临时激活文件可能冲突。
```

## 5. 训练轮数判断

FORGE 主实验默认脚本使用 50 epochs。这个数值是保守上限，不代表必须训练到最后一轮才有用。

估算：

```text
FORGE train patches ≈ 20482
batch-size = 2
steps / epoch ≈ 10241
50 epochs ≈ 51 万 optimization steps
```

因此 50 轮从 step 数看已经很大。实际是否收敛应看：

```text
train_loss 是否下降；
val_loss 是否平台化；
best.pt 出现在哪一轮；
QC 图是否过平滑；
residual 是否偷走深层反射。
```

推荐实际执行顺序：

```text
1 epoch smoke:
  检查路径、显存、checkpoint、日志。

5 epoch pilot:
  检查 loss 数值、速度、是否 NaN。

10 epoch seed42:
  初步判断下降趋势。

再决定是否跑 50 epoch x 3 seeds。
```

如果 10-20 epoch 后 val_loss 已平台化，50 epochs 只是保存 best.pt 的保险上限。

## 6. 推荐实验顺序

不要跳步。推荐顺序：

```text
Step 0: 训练前最终检查
Step 1: FORGE 1 epoch 短训 smoke
Step 2: FORGE 5/10 epoch pilot
Step 3: FORGE 3 seed self-supervised 主实验
Step 4: FORGE 模型消融
Step 5: Marmousi supervised 上界实验
Step 6: Marmousi 模型消融
Step 7: 从 best.pt 预测 clean/residual
Step 8: QC 图和指标评估
Step 9: 汇总 summary
Step 10: 视结果决定是否跑 Reptile 小样本
Step 11: F3 post-stack 补充实验，可选
```

核心实验：

```text
FORGE 3 seed 主实验；
FORGE 模型消融；
Marmousi supervised 上界；
Marmousi 模型消融；
QC 图和 residual 泄漏检查。
```

Reptile 和 F3 是补充，不应作为第一轮主贡献。

## 7. 固定消融设计

模型消融：

```text
full
plain_resunet
no_haar
no_ssm
```

解释：

```text
full vs plain_resunet:
  完整领域化结构是否优于普通 ResUNet。

full vs no_haar:
  Haar 多频带下采样是否有贡献。

full vs no_ssm:
  时间轴 / 横向道集方向扫描是否有贡献。
```

如果 `no_haar` 或 `no_ssm` 更好，必须如实记录，不能强行写模块有效。

loss 消融：

```text
no_phase
no_guard
no_fk_suppress
```

解释：

```text
no_phase:
  检查 Hilbert phase loss 是否保护波形相位。

no_guard:
  检查 residual guard 是否减少反射泄漏。

no_fk_suppress:
  检查 f-k 面波区压制是否必要。
```

## 8. 关键命令

训练前检查：

```powershell
Set-Location D:\seismic_swp_selfsup
$env:PYTHONIOENCODING='utf-8'
conda run -n d2l python -m compileall -q src scripts
conda run -n d2l python -m src.seismic_swp.train_selfsup --help
conda run -n d2l python -m src.seismic_swp.train_supervised --help
conda run -n d2l python -m src.seismic_swp.train_reptile --help
conda run -n d2l python scripts\smoke_check_project.py
```

FORGE 1 epoch smoke：

```powershell
conda run -n d2l python -m src.seismic_swp.train_selfsup `
  --data-root D:\datasets\utah_forge\processed_npy\2d `
  --run-dir work\runs\forge_smoke_seed42 `
  --epochs 1 `
  --batch-size 2 `
  --base-ch 24 `
  --model-variant full `
  --patch-t 256 `
  --patch-x 128 `
  --stride-t 128 `
  --stride-x 64 `
  --dt 0.001 `
  --dx 25.0 `
  --fmin 4.0 `
  --fmax 45.0 `
  --vmax 1200.0 `
  --use-checkpoint `
  --seed 42
```

FORGE 3080 Ti 主实验：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_forge_stage1_3080ti.ps1
```

FORGE 消融：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_ablation_forge.ps1
```

Marmousi supervised：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_marmousi_stage1_3080ti.ps1
```

Marmousi 消融：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_ablation_marmousi.ps1
```

## 9. 写作边界

可以写：

```text
本项目构建了一个面向真实 shot-gather 的自监督 surface-wave attenuation 框架。
模型通过多频带表示、方向化长程建模和相位/结构约束处理面波与弱反射重叠的问题。
FORGE 是主真实数据，Marmousi synthetic 是有标签上界和辅助消融。
```

不能写：

```text
证明模型适用于所有地震噪声；
证明 F3 是 ground-roll benchmark；
证明复杂模块天然更好；
证明真实地下结构被恢复；
仅凭 synthetic Marmousi 结果推广到真实野外。
```

如果实验结果不支持模块贡献，应写成局限或负结果：

```text
当前数据规模和自监督目标下，某模块未带来稳定收益；
可能原因包括数据量、噪声形态、loss 权重或模块优化难度。
```

## 10. 后续最重要的判断

后续不要只看 loss，要重点看：

```text
1. f-k 面波区能量是否下降；
2. 非面波区能量是否保留；
3. deep window 是否被过平滑；
4. residual 是否偷走反射；
5. full 是否稳定优于 plain_resunet/no_haar/no_ssm；
6. 3 seed 是否一致，而不是单 seed 偶然提升。
```

