# 自监督地震面波去除与弱反射保护

本项目用于构建一个面向地震波去噪 / 面波去除 / ground-roll attenuation 的最小可行科研代码框架。核心目标不是堆叠 CV/NLP 模块，而是把小波分解、方向化 SSM/Mamba-like 扫描和相位约束改造成与地震数据特性相匹配的结构。

详细项目介绍、后续实验方案和逐步运行命令见：

```text
EXPERIMENT_PLAN.md
```

依赖说明见：

```text
DEPENDENCIES.txt
requirements.txt
```

## 1. 研究目标

本项目研究的问题是：

```text
在没有干净标签的真实地震数据中，如何压制面波/ground roll/近地表相干噪声，
同时尽量保护深层弱反射的振幅、相位和同相轴结构。
```

面波通常具有低频、低视速度、强横向相干特征；但深层弱反射也可能低频、弱能量、连续性差。因此不能简单做低频滤波，也不能只追求视觉上更干净。真正需要检查的是：

```text
1. 面波区能量是否下降；
2. 非面波反射频带是否保留；
3. residual 是否偷走深层反射；
4. clean section 的相位和结构是否被破坏。
```

## 2. 核心科研假设

本项目采用克制的假设：

```text
在自监督条件下，可以利用 f-k 低视速度先验、Hilbert 相位一致性、
结构连续性和 residual guard 训练一个残差式去噪网络；
Haar 小波和方向化 SSM 只作为地震数据适配结构，而不是简单模块堆砌。
```

不把论文写成：

```text
为了提升精度，我们引入了 Mamba 和小波模块。
```

应写成：

```text
地震记录具有时间轴波形延续和横向道集连续性；
面波与反射在频率上重叠，因此需要多频带表示和方向化长程建模，
并用相位/结构约束保护深层弱信号。
```

## 2.5. 项目没有做什么（重要边界声明）

本项目不是万能去噪方案，以下内容不在当前范围内：

```text
1. 没有声称能替代传统 f-k / Radon / curvelet 变换方法；
2. 没有声称对所有类型地震噪声都有效；
3. 没有把 F3 post-stack 数据当作主面波 benchmark；
4. 没有正式证明真实地下结构恢复，只做面波压制与弱反射保护实验；
5. 没有使用 Optuna 自动超参搜索（标记为后期可选）；
6. 没有引入额外复杂模块（Restormer、Swin Transformer 等），
   所有模块都有明确地震物理动机。
```

## 3. 方法结构

模型主体是 ResUNet-like 编码器-解码器：

```text
输入 noisy/masked seismic patch [B, 2, T, N]
  -> stem convolution
  -> Haar wavelet downsampling
  -> time-axis + trace-axis bidirectional SSM scan
  -> Haar wavelet downsampling
  -> bottleneck directional SSM
  -> decoder with skip connections
  -> residual prediction
  -> clean = observed - residual
```

核心模块：

```text
Haar wavelet downsampling:
  提供多频带表示，帮助区分低频相干面波和反射细节。

Directional SSM / Mamba-like scan:
  沿时间轴建模波形延续，沿道向建模横向同相轴连续性。

Self-supervised f-k loss:
  压制低视速度面波区，同时保护非面波反射区。

Hilbert phase loss:
  保护波形相位，尤其是深层弱信号。

Structure loss:
  约束局部时间/空间梯度，减少同相轴被抹平。

Residual guard:
  防止 residual 把反射能量也吸走。
```

## 4. 代码结构

核心代码：

```text
src\seismic_swp\model.py                  # full 模型：Haar + directional SSM + residual denoising
src\seismic_swp\baseline_models.py        # full / no_haar / no_ssm / plain_resunet 消融变体
src\seismic_swp\losses.py                 # self-supervised loss + supervised synthetic loss
src\seismic_swp\data.py                   # .npy 自监督数据集 + .npz 有监督合成数据集
src\seismic_swp\train_selfsup.py          # Utah/F3 自监督训练
src\seismic_swp\train_supervised.py       # Marmousi synthetic 有监督训练
src\seismic_swp\train_reptile.py          # Reptile 小样本元学习入口
src\seismic_swp\predict.py                # checkpoint 推理，输出 clean/residual
src\seismic_swp\evaluate_predictions.py   # field/synthetic 指标评估
src\seismic_swp\visualize_qc.py           # section/f-k/deep/wiggle QC 图
src\seismic_swp\synthetic_ground_roll.py  # Marmousi 参数化面波生成
```

实验脚本：

```text
scripts\make_toy_data.py
scripts\assess_f3_sources.py
scripts\assess_forge_sources.py
scripts\prepare_forge_2d.py
scripts\prepare_forge_3d_shots.py
scripts\prepare_forge_3d_correlated_subset.py
scripts\prepare_marmousi_ground_roll.py
scripts\prepare_datasets_oneclick.ps1
scripts\apply_fk_filter.py
scripts\summarize_runs.py
scripts\run_f3_smoke.ps1
scripts\run_f3_stage1_selfsup.ps1
scripts\run_f3_stage3_reptile.ps1
scripts\run_f3_stage1_3080ti.ps1
scripts\run_forge_stage1_3080ti.ps1
scripts\run_marmousi_stage1_3080ti.ps1
scripts\run_ablation_f3.ps1
scripts\run_ablation_forge.ps1
scripts\run_ablation_marmousi.ps1
scripts\run_forge_stage3_reptile.ps1
scripts\run_qc_f3.ps1
scripts\run_qc_prediction.ps1
```

## 5. 数据集定位

| 数据集 | 用途 | 论文定位 |
| --- | --- | --- |
| Marmousi + synthetic ground roll | 有 clean reference 的可控实验 | 主合成实验 |
| Utah FORGE shot gathers | 真实炮集自监督实验 | 主真实实验 |
| F3 Demo 2023 | post-stack field denoising | 补充实验 |

重要说明：

```text
F3 Demo 2023 不是 raw shot-gather ground-roll benchmark。
它只能作为 post-stack field denoising / weak-reflection preservation 补充验证。
主真实数据应使用 Utah FORGE shot gathers。
```

## 6. 当前下载状态

你已经把数据下载到：

```text
C:\Users\10403\Downloads
```

已检查到：

```text
2D-and-3D-Files-List.xls
2D_seismic_data.zip
Navigation.zip
Velocity.zip
1-300c.zip
elastic-marmousi-model.tar.gz
F3_Demo_2023.zip
```

推荐后续整理到：

```text
D:\datasets\utah_forge\raw
D:\datasets\marmousi\raw
```

具体复制、检查、转换命令见 `EXPERIMENT_PLAN.md`。

当前已处理数据状态：

```text
Utah FORGE 2D:
  输出目录: D:\datasets\utah_forge\processed_npy\2d
  .npy 文件数: 333
  形状分布: 166 个 (4001, 167), 166 个 (16001, 167), 1 个 (16001, 6)
  采样间隔: dt = 0.001 s
  训练注意: FORGE 训练、预测评估、f-k/QC 命令必须使用 --dt 0.001
  Pilot_Auxes.npy: 只有 6 道，小于默认 patch_x=128，会被 Dataset 自动跳过

Marmousi synthetic ground roll:
  输出目录: D:\datasets\marmousi\synthetic_ground_roll
  数据划分: train=35, val=7, test=7
  Patch 大小: 256 x 128
  采样间隔: dt = 0.004 s
```

一键数据处理脚本：

```powershell
# 只检查和复制下载包，不解压、不转换
powershell -ExecutionPolicy Bypass -File scripts\prepare_datasets_oneclick.ps1 -Mode Check

# 推荐先跑：复制 + 检查 + 小规模 Utah FORGE 转换 + 小规模 Marmousi synthetic
powershell -ExecutionPolicy Bypass -File scripts\prepare_datasets_oneclick.ps1 -Mode Smoke

# 全量处理 Utah FORGE 2D 和 Marmousi synthetic
powershell -ExecutionPolicy Bypass -File scripts\prepare_datasets_oneclick.ps1 -Mode Full
```

3D correlated 包较大，默认不处理。需要时显式添加：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_datasets_oneclick.ps1 -Mode Smoke -IncludeForge3D
```

## 7. 快速环境检查

```powershell
Set-Location D:\seismic_swp_selfsup
conda run -n d2l python -m compileall -q src scripts
```

依赖检查：

```powershell
conda run -n d2l python -c "import torch, numpy, matplotlib, segyio; print('deps ok')"
```

查看训练入口：

```powershell
conda run -n d2l python -m src.seismic_swp.train_selfsup --help
conda run -n d2l python -m src.seismic_swp.train_supervised --help
conda run -n d2l python -m src.seismic_swp.train_reptile --help
```

不要并行运行多个 `conda run` 命令。

Smoke test（模型+loss 随机张量前向，不读真实数据）：

```powershell
Set-Location D:\seismic_swp_selfsup
$env:PYTHONPATH="D:\seismic_swp_selfsup\src"
conda run -n d2l python scripts\smoke_check_project.py
```

如果模块路径无法导入，先设置 PYTHONPATH 再运行。

## 8. 后续实验顺序

完整命令见 `EXPERIMENT_PLAN.md`。推荐顺序：

```text
1. 训练前最终检查；
2. FORGE 1 epoch 短训 smoke；
3. FORGE 3 seed self-supervised 主实验；
4. FORGE 模型消融；
5. Marmousi supervised 上界实验；
6. Marmousi 模型消融；
7. 预测 clean/residual；
8. 生成 QC 图和 metrics.json；
9. 汇总 summary.csv / summary.json；
10. 视结果决定是否保留 Reptile 小样本实验；
11. F3 post-stack 补充实验可选。
```

如果使用 RTX 3080 Ti 级别显卡，优先使用这些更稳的启动脚本：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_forge_stage1_3080ti.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_ablation_forge.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_marmousi_stage1_3080ti.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_ablation_marmousi.ps1
```

FORGE 主实验脚本默认：

```text
batch-size = 2
base-ch = 24
patch = 256 x 128
dt = 0.001
启用 --use-checkpoint
seeds = 42, 43, 44
```

如果显存充裕，再把 batch-size 从 2 提到 4；如果仍然爆显存，优先把 batch-size 降到 1，不要先改模型结构。

## 9. 固定消融设计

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
  整体方法是否有效。

full vs no_haar:
  多频带小波分解是否真的有贡献。

full vs no_ssm:
  时间/道向长程建模是否真的有贡献。
```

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

## 10. 复杂模块为什么可能导致性能变差

复杂模块变多以后，性能反而下降是很常见的，尤其在自监督地震去噪中更容易出现。原因包括：

```text
1. 参数更多，数据量不够时更容易过拟合；
2. 非线性变换更深，原始地震振幅和相位更容易被扭曲；
3. 梯度传播路径更长，训练更不稳定；
4. 自监督 loss 没有 clean label，模型可能学到降低 loss 的捷径；
5. 面波和深层弱反射频率有重叠，复杂模块可能误删弱反射；
6. 模块越复杂，越容易出现 residual 泄漏，即把有效反射预测成噪声。
```

因此，复杂模块不是越多越好。模块如果不能被地震数据痛点解释，就很容易被审稿人认为是“堆模块”。

## 11. 为什么复杂模块最好加残差连接

残差连接的意义不是装饰，而是给复杂模块一个安全边界。

```text
1. 保留恒等映射路径：
   如果复杂模块暂时学不好，网络仍然可以接近输入，不会强迫所有信息穿过复杂变换。

2. 改善梯度传播：
   梯度可以通过 shortcut 回传，深层模块更容易训练。

3. 降低相位和振幅破坏：
   地震数据对波形相位敏感，残差路径能保留原始波形基底。

4. 更适合去噪任务：
   去噪本质上通常是估计噪声或干扰项，而不是重新生成完整地震记录。

5. 降低误删弱信号风险：
   clean = observed - residual 让网络只学习“应该删除什么”，比直接生成 clean 更保守。
```

本项目中有三类残差设计：

```text
HaarWaveletDown:
  wavelet_proj(coeff) + residual_conv(x)

Directional SSM block:
  y = x + fused_time_trace_scan

Final output:
  clean = observed - predicted_residual
```

如果后续发现复杂模块性能差，优先检查：

```text
1. residual 是否偷走深层反射；
2. phase loss 是否太弱；
3. residual guard 是否太弱；
4. 模型是否过拟合；
5. f-k 参数是否把有效反射误判成面波。
```

不要第一反应继续加模块。

## 12. 最终输出

训练输出：

```text
work\runs\<run_name>\config.json
work\runs\<run_name>\metrics.jsonl
work\runs\<run_name>\loss_curve.json
work\runs\<run_name>\best.pt
work\runs\<run_name>\last.pt
```

预测输出：

```text
work\predictions\<case>\*_clean.npy
work\predictions\<case>\*_residual.npy
```

QC 输出：

```text
work\qc\<case>\qc_panel.png
work\qc\<case>\deep_zoom.png
work\qc\<case>\wiggles.png
work\qc\<case>\metrics.json
```

汇总输出：

```text
work\results\summary.json
work\results\summary.csv
```
