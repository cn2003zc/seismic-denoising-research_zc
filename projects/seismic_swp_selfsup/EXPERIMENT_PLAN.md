# 最新实验方案：自监督地震面波去除与弱反射保护

本文档是当前项目的最新执行手册。数据处理已经完成，后续重点是：先做短训确认，再跑正式训练、消融、预测、QC 和结果汇总。

所有命令默认在 Windows PowerShell 中执行：

```powershell
Set-Location D:\seismic_swp_selfsup
```

默认环境：

```powershell
conda run -n d2l python --version
```

注意：不要并行运行多个 `conda run`。Windows 下 conda 临时激活文件可能冲突。

## 0. 当前状态

### 0.1 已处理数据

```text
Utah FORGE 2D:
  输出目录: D:\datasets\utah_forge\processed_npy\2d
  .npy 文件数: 333
  形状分布:
    166 个 (4001, 167)
    166 个 (16001, 167)
    1 个 (16001, 6)  即 Pilot_Auxes.npy
  采样间隔: dt = 0.001 s
  字节序: little-endian
  训练注意: FORGE 训练、预测评估、f-k/QC 必须使用 --dt 0.001
  Pilot_Auxes.npy: 只有 6 道，小于 patch_x=128，默认不会进入训练 patch

Marmousi synthetic ground roll:
  输出目录: D:\datasets\marmousi\synthetic_ground_roll
  数据划分: train=35, val=7, test=7
  Patch 大小: 256 x 128
  Clean section: (1024, 512)
  采样间隔: dt = 0.004 s
```

### 0.2 本地已验证

```text
PowerShell 脚本解析: 通过
Python compileall: 通过
train_selfsup --help: 通过
train_supervised --help: 通过
train_reptile --help: 通过
FORGE Dataset: train=20482, val=5082
Marmousi Dataset: train=35, val=7, test=7
Reptile task sampler: 266 个任务
模型 + loss smoke test: 通过
真实 FORGE batch 前向 + 反向: 通过
```

## 1. 项目目标

本项目做真实地震炮集中的面波 / ground roll / 近地表相干噪声压制，同时尽量保护深层弱反射。

核心科学问题：

```text
面波通常低频、低视速度、横向强相干；
深层弱反射也可能低频、弱能量、连续性差；
因此不能简单低频滤波，而要压制面波区域，同时保护非面波反射结构。
```

方法主线：

```text
ResUNet-like 编码器-解码器
  + Haar 小波多频带下采样
  + 时间轴 / 横向道集双方向 SSM 扫描
  + f-k 面波区域自监督约束
  + Hilbert 相位一致性
  + 结构连续性约束
  + residual guard
  + clean = observed - predicted_residual
```

论文叙事不要写成“为了提高精度引入模块”，而要写成：

```text
地震道集存在时间轴波形延续和横向同相轴连续性；
面波与弱反射存在频率重叠；
因此需要多频带表示、方向化长程建模和相位/结构保护约束。
```

## 2. 总实验顺序

推荐按下面顺序执行：

```text
Step 0: 训练前最终检查
Step 1: FORGE 1 epoch 短训 smoke
Step 2: FORGE 3 seed 自监督主实验
Step 3: FORGE 模型消融
Step 4: Marmousi supervised 上界实验
Step 5: Marmousi 模型消融
Step 6: 预测 clean/residual
Step 7: QC 图和指标评估
Step 8: 汇总结果
Step 9: 可选 Reptile 小样本实验
Step 10: 可选 F3 post-stack 补充实验
```

最核心结果：

```text
FORGE 3 seed 主实验
FORGE 模型消融
Marmousi supervised 上界实验
Marmousi 模型消融
QC 图和 residual 泄漏检查
```

Reptile 和 F3 是补充，不是第一轮必须。

## 3. Step 0：训练前最终检查

目的：确认代码、数据、入口和脚本都可用。

### 3.1 Python 编译检查

```powershell
Set-Location D:\seismic_swp_selfsup
conda run -n d2l python -m compileall -q src scripts
```

成功标准：无输出、退出码为 0。

### 3.2 训练入口检查

```powershell
conda run -n d2l python -m src.seismic_swp.train_selfsup --help
conda run -n d2l python -m src.seismic_swp.train_supervised --help
conda run -n d2l python -m src.seismic_swp.train_reptile --help
```

成功标准：三个命令都能打印参数说明。

### 3.3 数据可读性检查

FORGE：

```powershell
conda run -n d2l python -c "from src.seismic_swp.data import SeismicPatchDataset; root=r'D:\datasets\utah_forge\processed_npy\2d'; train=SeismicPatchDataset(root,'train',patch_t=256,patch_x=128,stride_t=128,stride_x=64,val_fraction=0.2,mask_ratio=0.08,seed=42); val=SeismicPatchDataset(root,'val',patch_t=256,patch_x=128,stride_t=128,stride_x=64,val_fraction=0.2,mask_ratio=0.08,seed=42); s=train[0]; print('FORGE train/val',len(train),len(val)); print('sample',tuple(s['model_input'].shape),tuple(s['observed'].shape),tuple(s['mask'].shape)); print('pilot', any('Pilot_Auxes' in str(train.files[r.file_index]) for r in train.records), any('Pilot_Auxes' in str(val.files[r.file_index]) for r in val.records))"
```

预期输出：

```text
FORGE train/val 20482 5082
sample (2, 256, 128) (1, 256, 128) (1, 256, 128)
pilot False False
```

Marmousi：

```powershell
conda run -n d2l python -c "from src.seismic_swp.data import SupervisedNPZPatchDataset; root=r'D:\datasets\marmousi\synthetic_ground_roll'; train=SupervisedNPZPatchDataset(root,'train'); val=SupervisedNPZPatchDataset(root,'val'); test=SupervisedNPZPatchDataset(root,'test'); s=train[0]; print('Marmousi train/val/test',len(train),len(val),len(test)); print('sample',tuple(s['model_input'].shape),tuple(s['observed'].shape),tuple(s['target'].shape),tuple(s['mask'].shape))"
```

预期输出：

```text
Marmousi train/val/test 35 7 7
sample (2, 256, 128) (1, 256, 128) (1, 256, 128) (1, 256, 128)
```

### 3.4 模型和 loss smoke test

```powershell
conda run -n d2l python scripts\smoke_check_project.py
```

成功标准：

```text
Smoke test passed.
```

### 3.5 FORGE 真实 batch 前向反向检查

```powershell
conda run -n d2l python -c "import torch; from torch.utils.data import DataLoader; from src.seismic_swp.data import SeismicPatchDataset; from src.seismic_swp.baseline_models import build_model; from src.seismic_swp.losses import SelfSupervisedLossConfig, SelfSupervisedSurfaceWaveLoss; ds=SeismicPatchDataset(r'D:\datasets\utah_forge\processed_npy\2d','train',patch_t=256,patch_x=128,stride_t=128,stride_x=64,val_fraction=0.2,mask_ratio=0.08,seed=42); batch=next(iter(DataLoader(ds,batch_size=2,shuffle=False,num_workers=0))); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=build_model('full',in_ch=2,base_ch=24,use_checkpoint=True).to(device).train(); crit=SelfSupervisedSurfaceWaveLoss(SelfSupervisedLossConfig(dt=0.001,dx=25.0,fmin=4.0,fmax=45.0,vmax=1200.0)); x=batch['model_input'].to(device); obs=batch['observed'].to(device); mask=batch['mask'].to(device); out=model(x); loss,logs=crit({k:v.float() for k,v in out.items()},obs.float(),mask.float()); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),0.5); print('device',device); print('batch',tuple(x.shape)); print('loss',float(loss.detach().cpu())); print('backward_ok')"
```

成功标准：

```text
backward_ok
```

## 4. Step 1：FORGE 1 epoch 短训 smoke

目的：上服务器后先确认 checkpoint、日志、验证循环都能跑完。这个不是正式实验结果。

```powershell
Set-Location D:\seismic_swp_selfsup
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

成功标准：

```text
work\runs\forge_smoke_seed42\config.json
work\runs\forge_smoke_seed42\metrics.jsonl
work\runs\forge_smoke_seed42\loss_curve.json
work\runs\forge_smoke_seed42\best.pt
work\runs\forge_smoke_seed42\last.pt
```

失败时优先检查：

```text
1. CUDA 显存是否不足；
2. batch-size 是否需要降到 1；
3. FORGE 路径是否正确；
4. --dt 是否误写成 0.004。
```

## 5. Step 2：FORGE 3 seed 自监督主实验

这是主真实数据实验。

推荐直接运行：

```powershell
Set-Location D:\seismic_swp_selfsup
powershell -ExecutionPolicy Bypass -File scripts\run_forge_stage1_3080ti.ps1
```

该脚本设置：

```text
seeds = 42, 43, 44
epochs = 50
batch-size = 2
base-ch = 24
patch = 256 x 128
stride = 128 x 64
dt = 0.001
dx = 25.0
fmin = 4.0
fmax = 45.0
vmax = 1200.0
use-checkpoint = True
```

输出：

```text
work\runs\forge_stage1_selfsup_3080ti_seed42
work\runs\forge_stage1_selfsup_3080ti_seed43
work\runs\forge_stage1_selfsup_3080ti_seed44
```

每个 run 应包含：

```text
config.json
metrics.jsonl
loss_curve.json
best.pt
last.pt
```

成功标准：

```text
1. 三个 seed 都有 best.pt；
2. metrics.jsonl 行数等于 epochs；
3. val_loss 没有 NaN；
4. loss 曲线整体可解释，不要求单调下降；
5. 后续 QC 中 residual 不应明显偷走深层反射。
```

## 6. Step 3：FORGE 模型消融

目的：证明不是简单模块堆砌。

```powershell
Set-Location D:\seismic_swp_selfsup
powershell -ExecutionPolicy Bypass -File scripts\run_ablation_forge.ps1
```

消融变体：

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

输出：

```text
work\runs\forge_ablation_full_seed42
work\runs\forge_ablation_plain_resunet_seed42
work\runs\forge_ablation_no_haar_seed42
work\runs\forge_ablation_no_ssm_seed42
```

成功标准：

```text
1. 四个 run 都完成；
2. 每个 run 都有 best.pt 和 metrics.jsonl；
3. full 在 loss/QC/f-k 指标上至少不劣于 plain_resunet；
4. 如果 no_haar 或 no_ssm 更好，要如实记录，不能硬写模块有效。
```

## 7. Step 4：Marmousi supervised 上界实验

目的：在有 clean reference 的合成面波场景下，检查模型是否具备基本去面波能力。

```powershell
Set-Location D:\seismic_swp_selfsup
powershell -ExecutionPolicy Bypass -File scripts\run_marmousi_stage1_3080ti.ps1
```

输出：

```text
work\runs\marmousi_stage1_supervised_3080ti_seed42
work\runs\marmousi_stage1_supervised_3080ti_seed43
work\runs\marmousi_stage1_supervised_3080ti_seed44
```

关注指标：

```text
val_loss
val_l1
val_spectrum
val_phase
val_structure
val_mae
val_psnr
```

成功标准：

```text
1. 三个 seed 都完成；
2. val_mae 合理下降；
3. val_psnr 有改善；
4. residual 不应明显包含 clean 反射结构。
```

## 8. Step 5：Marmousi 模型消融

目的：在有标签合成数据上辅助验证模块贡献。

```powershell
Set-Location D:\seismic_swp_selfsup
powershell -ExecutionPolicy Bypass -File scripts\run_ablation_marmousi.ps1
```

输出：

```text
work\runs\marmousi_ablation_full_seed42
work\runs\marmousi_ablation_plain_resunet_seed42
work\runs\marmousi_ablation_no_haar_seed42
work\runs\marmousi_ablation_no_ssm_seed42
```

成功标准：

```text
1. 四个变体都完成；
2. full 相比 plain_resunet 有合理优势，或至少 QC 更稳；
3. 如果某模块拖后腿，要在论文中解释为局限，而不是强行夸大。
```

## 9. Step 6：预测 clean/residual

训练完成后，需要从 checkpoint 生成 clean 和 residual，用于 QC。

### 9.1 FORGE 示例

先选一个真实文件，例如：

```powershell
Get-ChildItem D:\datasets\utah_forge\processed_npy\2d -Filter *.npy | Select-Object -First 5 Name
```

把 `<your_forge_file.npy>` 换成真实文件名：

```powershell
Set-Location D:\seismic_swp_selfsup
conda run -n d2l python -m src.seismic_swp.predict `
  --checkpoint work\runs\forge_stage1_selfsup_3080ti_seed42\best.pt `
  --input D:\datasets\utah_forge\processed_npy\2d\<your_forge_file.npy> `
  --out-dir work\predictions\forge_stage1_seed42_sample
```

输出：

```text
work\predictions\forge_stage1_seed42_sample\*_clean.npy
work\predictions\forge_stage1_seed42_sample\*_residual.npy
```

### 9.2 Marmousi 示例

Marmousi supervised 数据是 patch `.npz`，预测通常先用于模型检查；如果要做完整剖面预测，需要额外准备完整 noisy section。第一轮论文图优先用 patch 级 GT 对比和 FORGE 真实炮集 QC。

## 10. Step 7：QC 图和指标评估

### 10.1 FORGE QC

```powershell
Set-Location D:\seismic_swp_selfsup
conda run -n d2l python -m src.seismic_swp.visualize_qc `
  --input D:\datasets\utah_forge\processed_npy\2d\<your_forge_file.npy> `
  --clean work\predictions\forge_stage1_seed42_sample\<your_forge_file>_clean.npy `
  --residual work\predictions\forge_stage1_seed42_sample\<your_forge_file>_residual.npy `
  --out-dir work\qc\forge_stage1_seed42_sample
```

FORGE 指标：

```powershell
conda run -n d2l python -m src.seismic_swp.evaluate_predictions `
  --input D:\datasets\utah_forge\processed_npy\2d\<your_forge_file.npy> `
  --clean work\predictions\forge_stage1_seed42_sample\<your_forge_file>_clean.npy `
  --residual work\predictions\forge_stage1_seed42_sample\<your_forge_file>_residual.npy `
  --out-json work\qc\forge_stage1_seed42_sample\metrics.json `
  --dt 0.001 `
  --dx 25.0 `
  --fmin 4.0 `
  --fmax 45.0 `
  --vmax 1200.0
```

判断标准：

```text
1. residual 主要包含低视速度强相干面波；
2. residual 不应出现明显深层反射同相轴；
3. clean 中深层弱反射不能大面积断裂；
4. f-k 面波区能量应降低；
5. 非面波区域能量不能大幅损失。
```

## 11. Step 8：结果汇总

```powershell
Set-Location D:\seismic_swp_selfsup
conda run -n d2l python scripts\summarize_runs.py `
  --runs-root work\runs `
  --out-dir work\results
```

输出：

```text
work\results\summary.json
work\results\summary.csv
```

汇总表建议：

```text
Table 1: FORGE self-supervised main experiment, 3 seeds
Table 2: FORGE model ablation
Table 3: Marmousi supervised upper-bound, 3 seeds
Table 4: Marmousi model ablation
```

图建议：

```text
Figure 1: Method overview
Figure 2: FORGE input / clean / residual / f-k spectrum
Figure 3: FORGE deep weak-reflection zoom
Figure 4: Marmousi noisy / clean prediction / residual / target
Figure 5: Ablation comparison
```

## 12. Step 9：可选 Reptile 小样本实验

只有在 FORGE 主实验和消融稳定后再跑。

```powershell
Set-Location D:\seismic_swp_selfsup
powershell -ExecutionPolicy Bypass -File scripts\run_forge_stage3_reptile.ps1
```

输出：

```text
work\runs\forge_stage3_reptile_seed42
work\runs\forge_stage3_reptile_seed43
work\runs\forge_stage3_reptile_seed44
```

保留条件：

```text
1. query_loss 比普通 self-supervised 初始化更好；
2. QC 中 residual 泄漏不增加；
3. 至少两个 seed 支持该趋势。
```

如果不稳定或提升不明显，论文中不要把 Reptile 写成核心贡献，最多放 future work。

## 13. Step 10：可选 F3 补充实验

F3 不是 raw shot-gather ground-roll benchmark，只能作为 post-stack field denoising / weak-reflection preservation 补充。

```powershell
Set-Location D:\seismic_swp_selfsup
powershell -ExecutionPolicy Bypass -File scripts\run_f3_stage1_3080ti.ps1
```

F3 的 `dt` 保持 `0.004`，不要套用 FORGE 的 `0.001`。

QC：

```powershell
Set-Location D:\seismic_swp_selfsup
powershell -ExecutionPolicy Bypass -File scripts\run_qc_f3.ps1
```

论文写法：

```text
F3 is used only as a post-stack field denoising and weak-reflection preservation check.
It is not used as a raw ground-roll attenuation benchmark.
```

## 14. 日志与 checkpoint 检查

每个训练 run 都应该包含：

```text
config.json
metrics.jsonl
loss_curve.json
best.pt
last.pt
```

检查命令示例：

```powershell
Get-ChildItem work\runs\forge_stage1_selfsup_3080ti_seed42
Get-Content work\runs\forge_stage1_selfsup_3080ti_seed42\metrics.jsonl | Select-Object -Last 3
```

成功标准：

```text
1. config.json 记录了所有训练参数；
2. metrics.jsonl 每个 epoch 一行；
3. loss_curve.json 可用于画曲线；
4. best.pt 和 last.pt 都存在；
5. checkpoint 包含 model / optimizer / scheduler / RNG 状态。
```

## 15. 失败排查

### 15.1 CUDA OOM

优先顺序：

```text
1. batch-size 2 -> 1；
2. 保持 --use-checkpoint；
3. 不要先改模型结构；
4. 仍然 OOM 再考虑 base-ch 24 -> 16。
```

### 15.2 val 没有样本

当前代码已针对 FORGE 的 167 道数据做了文件/炮号级 fallback split。若再次出现：

```text
1. 检查 patch_x 是否大于道数；
2. 检查 D:\datasets\utah_forge\processed_npy\2d 是否为空；
3. 检查是否误用了 2d_smoke 或只有 Pilot_Auxes 的目录。
```

### 15.3 f-k loss 异常

优先检查：

```text
FORGE: --dt 0.001
Marmousi: dt 0.004
F3: dt 0.004
dx 是否和数据道间距假设一致
fmin/fmax/vmax 是否过度覆盖反射区
```

### 15.4 residual 偷走反射

优先检查：

```text
1. residual_guard 是否太弱；
2. phase loss 是否太弱；
3. f-k mask 是否覆盖了反射能量；
4. 模型是否过拟合；
5. 是否需要降低训练 epoch 或调整 loss 权重。
```

## 16. 当前不做的事情

为了保持最小可行原则，当前不做：

```text
1. 不加入 Optuna 自动调参；
2. 不新增 Restormer / Swin / ConvNeXt 等模块；
3. 不新增新的 loss；
4. 不把 F3 当成主面波 benchmark；
5. 不把 Reptile 写成核心贡献，除非实验确实稳定提升；
6. 不根据单次结果临时改评价标准。
```

## 17. 最终执行清单

```text
[x] FORGE 2D 数据处理完成
[x] Marmousi synthetic 数据处理完成
[x] FORGE dt 校正为 0.001
[x] FORGE Dataset train/val 可用
[x] Pilot_Auxes 默认不进入训练
[x] Marmousi Dataset 可用
[x] Reptile task sampler 可用
[x] 模型和 loss smoke test 通过
[x] FORGE 真实 batch 前向反向通过
[ ] FORGE 1 epoch 短训 smoke
[ ] FORGE 3 seed 自监督主实验
[ ] FORGE 模型消融
[ ] Marmousi supervised 上界实验
[ ] Marmousi 模型消融
[ ] 预测 clean/residual
[ ] QC 图和 metrics.json
[ ] summary.csv / summary.json
[ ] 可选 Reptile
[ ] 可选 F3
```
