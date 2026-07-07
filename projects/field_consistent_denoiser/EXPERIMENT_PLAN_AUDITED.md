# Field-Consistent Denoiser 审计后实验方案

本文档是老项目 `D:\field_consistent_denoiser` 的可执行实验方案。它刻意不夸大当前结果：先修数据和实验定义，再跑 P3/P4/P4.5/P5。每一步都给出可直接执行的命令和停止条件。

默认环境：

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python --version
```

不要并行运行多个 `conda run`。

## 0. 当前判断

当前项目不能直接按“Field-Consistent 方法已验证”写论文。可靠程度分层如下：

```text
已支持：
  naive FK/Dip early fusion 在历史 P3 监督实验中显著变差。

需要复核：
  field noise 训练带来的 PSNR 增益。

仍是假设：
  FK/Dip attention 有效；
  physics loss 有效；
  self-supervised ground-roll suppression 有效。
```

原因：历史 `marmousi_field` 数据曾存在尺度异常且 manifest 未记录该配置；当前已重建并写入 manifest，但 P3/P4/P4.5/P5 的历史结果仍需用当前数据复跑。另一个限制是：P4 是监督筛选，P4.5 的 N2N 目标不等价于去除原始 field noise。

## 1. Step 1：环境检查

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python -c "import numpy, scipy, matplotlib, seaborn, torch, segyio; print('deps ok')"
conda run -n d2l python -m compileall -q src scripts
```

通过标准：

```text
deps ok
compileall 无报错
```

## 2. Step 2：项目状态检查

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python scripts\run_all.py --status
```

用途：

```text
确认 Marmousi、patch、F3、A0 profiling、P3 results 是否存在。
```

## 3. Step 3：当前数据审计

先不要训练。先审计当前数据：

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python scripts\audit_data_state.py `
  --patch-root data\patches `
  --out-json experiments\data_audit\before_rebuild.json
```

重点看：

```text
marmousi_field noise_std 是否约为 0.1；
marmousi_field noisy_clean_psnr 是否合理；
manifest 是否记录 marmousi_field。
```

停止条件：

```text
如果 marmousi_field noise_std 仍是几百/几千，禁止跑 P3/P4/P5。
```

## 4. Step 4：重建 normalized field-noise patches

前置条件：

```text
data\f3\noise_bank.npy 存在
data\patches\marmousi_clean\train\*.npz 存在
```

执行：

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python scripts\rebuild_field_noise_patches.py `
  --clean-root data\patches\marmousi_clean `
  --noise-bank data\f3\noise_bank.npy `
  --out-root data\patches\marmousi_field `
  --target-std 0.1 `
  --seed 42 `
  --backup-existing
```

说明：

```text
旧的 marmousi_field 会被备份为 marmousi_field_broken_backup_时间戳。
新的 marmousi_field 使用 patch-level field noise sampling。
每个 noise patch 会归一化到 target_std=0.1。
manifest.json 会写入 field_noise_rebuild 信息。
```

## 5. Step 5：重建后审计

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python scripts\audit_data_state.py `
  --patch-root data\patches `
  --out-json experiments\data_audit\after_rebuild.json
```

通过标准：

```text
marmousi_field train/val/test 都存在；
noise_std 约等于 0.1；
clean_std 与 clean patch 同量级；
manifest 记录 marmousi_field；
noisy_clean_psnr 不再是巨大负值。
```

不通过就停止，不进入训练。

## 6. Step 6：重新跑 P3 监督受控实验

目的：复核 Early Fusion 负结果是否在修复数据后仍成立。

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python -m src.experiments.run_validation
```

输出：

```text
experiments\a_validation\all_results.json
experiments\a_validation\results_matrix.json
experiments\a_validation\phase3_analysis.md
```

判断标准：

```text
如果 amplitude_fkdip 仍显著低于 amplitude，Early Fusion 负结果成立；
如果 field noise 增益消失，不能再写 field noise 训练带来 3.7 dB。
```

注意：P3 是监督受控实验，不是自监督 ground-roll 方法证明。

## 7. Step 7：P3.5 Early Fusion 失败机理分析

前置条件：

```text
P3 checkpoint 存在；
P3 all_results.json 存在。
```

命令：

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python -m src.experiments.p35_mechanism_analysis
```

输出：

```text
experiments\p35_analysis\results.json
experiments\p35_analysis\feature_distribution.pdf
experiments\p35_analysis\frequency_response.pdf
experiments\p35_analysis\attention_entropy.pdf
```

写作纪律：

```text
如果代码没有提取真实 attention matrix，不要写“attention entropy 证明”。
最多写 channel dispersion / feature distribution analysis。
```

## 8. Step 8：P4 Attention 筛选

目的：筛选 Prior Injection 候选，不是最终方法验证。

当前 P4 是监督筛选：

```text
noisy -> clean
```

命令：

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python -m src.experiments.p4_screening `
  --noise marmousi_field `
  --epochs 40
```

输出：

```text
experiments\p4_screening\results.json
experiments\p4_screening\baseline\checkpoint_best.pt
experiments\p4_screening\A\checkpoint_best.pt
experiments\p4_screening\B\checkpoint_best.pt
experiments\p4_screening\C\checkpoint_best.pt
```

GO/NO-GO：

```text
至少一个 candidate 的 composite_score > baseline，才进入 P4.5。
如果没有任何候选超过 baseline，停止，不跑 P4.5。
```

论文写法：

```text
可以写 supervised screening；
不能写 self-supervised attention method 已验证。
```

## 9. Step 9：P4.5 Loss 筛选

前置条件：

```text
P4 至少一个候选超过 baseline。
```

自动读取 P4 最佳候选：

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python -m src.experiments.p45_loss_screening `
  --noise marmousi_field `
  --epochs 40
```

或手动指定：

```powershell
conda run -n d2l python -m src.experiments.p45_loss_screening `
  --attention B `
  --noise marmousi_field `
  --epochs 40
```

输出：

```text
experiments\p45_screening\results.json
```

GO/NO-GO：

```text
相对 L_recon_only，至少 2 项改善：
1. fk_suppression ↑
2. deep_coherence ↑
3. composite_score ↑
```

注意：

```text
P4.5 的 N2N target 是原 noisy patch，不天然等于去除原始 field noise。
如果结果不支持，不要硬写 physics loss 有效。
```

## 10. Step 10：P5 最终验证

前置条件：

```text
P4 GO 通过；
P4.5 GO 通过；
数据审计通过；
P3 复核完成。
```

命令：

```powershell
Set-Location D:\field_consistent_denoiser
conda run -n d2l python -m src.experiments.p5_full_eval --epochs 200
```

或手动指定：

```powershell
conda run -n d2l python -m src.experiments.p5_full_eval `
  --attention B `
  --loss FULL `
  --epochs 200
```

输出：

```text
experiments\p5\results.json
experiments\p5\progressive_integration.pdf
experiments\p5\best_model.pt
```

最终必须检查：

```text
GR_suppression 是否提升；
reflection_preservation 是否不下降；
deep_PSNR / deep_coherence 是否不下降；
visual residual 是否没有明显反射泄漏。
```

## 11. Step 11：可以写与不能写

可以写：

```text
We audit synthetic-field denoising experiments and show that naive FK/Dip early fusion can degrade controlled denoising performance.
```

完成 P4/P4.5/P5 前不能写：

```text
FK-guided attention improves self-supervised ground-roll suppression.
Physics-aware loss improves deep reflection preservation.
Field-consistent noise modeling has been proven to improve field generalization.
```

## 12. 最短执行清单

```powershell
Set-Location D:\field_consistent_denoiser

conda run -n d2l python -c "import numpy, scipy, matplotlib, seaborn, torch, segyio; print('deps ok')"
conda run -n d2l python -m compileall -q src scripts
conda run -n d2l python scripts\run_all.py --status
conda run -n d2l python scripts\audit_data_state.py --out-json experiments\data_audit\before_rebuild.json
conda run -n d2l python scripts\rebuild_field_noise_patches.py --clean-root data\patches\marmousi_clean --noise-bank data\f3\noise_bank.npy --out-root data\patches\marmousi_field --target-std 0.1 --seed 42 --backup-existing
conda run -n d2l python scripts\audit_data_state.py --out-json experiments\data_audit\after_rebuild.json
conda run -n d2l python -m src.experiments.run_validation
conda run -n d2l python -m src.experiments.p35_mechanism_analysis
conda run -n d2l python -m src.experiments.p4_screening --noise marmousi_field --epochs 40
conda run -n d2l python -m src.experiments.p45_loss_screening --noise marmousi_field --epochs 40
conda run -n d2l python -m src.experiments.p5_full_eval --epochs 200
```

这串命令不是建议一次性无脑跑完。每一步都有 GO/NO-GO。前一步不通过，后一步停止。
