# 实验方案 — Field-Consistent Denoiser

> **日期**: 2026-07-02
> **状态**: P1/P2/P3 已完成。P3.5/P4/P4.5/P5 代码修复完成，可直接运行。
> **原则**: 每个阶段只回答一个问题，只改变一个变量。

---

## 1. 已完成工作（无需重新运行）

### P1 — 基线复现 ✅

- Restormer + Noisier2Noise 在 Marmousi 合成数据上跑通
- CNN U-Net 基线验证完成
- 数据管线就绪：Marmousi 生成 → 噪声注入 → patch 提取 → train/val/test 划分

### P2 — 波场物理先验刻画 ✅

- FK 能量分布、倾角统计、相干性模式分析完成
- 先验的跨 inline/crossline/噪声水平稳定性已验证
- **核心发现**: 面波具有稳定、可泛化的 FK/倾角特征——支持将其作为注意力引导

### P3 — Early Fusion 验证（3×4 因子实验）✅

- 36 个 Restormer（3 噪声 × 4 输入表示 × 3 种子），200 epochs
- **H1（噪声类型有影响）**: p = 2.4×10⁻⁶ ✅
- **H2（Early Fusion 失败）**: p = 3.5×10⁻¹³，−5~−9 dB ✅
- **H3（交互效应）**: p = 0.050（边缘显著）⚠️
- 完整结果: `experiments/a_validation/all_results.json`

---

## 2. 已发现并修复的 Bug（2026-07-02 审查）

| ID | 严重程度 | 文件 | 问题 | 修复 |
|----|---------|------|------|------|
| B1 | **致命** | `field_prior_attention.py` | `_compute_fk_magnitude()` 对深度编码器特征做 FFT——FK 无物理意义 | 重写：从原始地震输入计算 FK/Dip 一次，`PriorGuidedRestormer` 将 prior 下采样后传给各编码器层 |
| B2 | **致命** | `p4_screening.py` | P4 筛选只用 val_loss，不符合 GO/NO-GO 复合分数标准 | 重写：复合分数 = 0.4×val + 0.3×FK_suppression + 0.3×deep_coherence |
| B3 | **致命** | `p35_mechanism_analysis.py` | FK+Dip 模型分析时输入零填充而非真实 FK/Dip | 修复：分析时计算真实 FK/Dip（`ComputeFK()` + `ComputeDip()` + std-matching） |
| B4 | 严重 | `noise_utils.py` | `FieldNoiseGenerator.generate()` 将一个 128×128 patch 中心填充到 1024×512 → 97% 为零 | **需要数据重建**（见 §6.1） |
| B5 | 严重 | `run_validation.py` vs `build_dataset.py` | 路径不匹配：`marmousi_field` vs `marmousi_field_extracted` | **运行前确认数据路径** |
| B6 | 严重 | `p5_full_eval.py` | "PSNR_shallow" 实际计算底部 20%，"PSNR_mid" 计算底部 50% | 修复：`zone_psnr(pred, target, t_start, t_end)`，正确划分 0-30%/30-60%/60-100% |
| B7 | 中等 | `p45_loss_screening.py` | 训练循环缺少 AMP、gradient clipping、scheduler | 修复：与 P4 Trainer 对齐（AMP + clip_grad_norm_(0.5) + CosineAnnealingLR） |
| B9 | 中等 | `p4_screening.py` | 无种子控制——不同候选初始化不同 | 修复：每轮调用 `set_global_seed()`，DataLoader 固定 generator |
| B10 | 中等 | `field_prior_attention.py` | 倾角计算逐 batch 循环——低效 | 修复：向量化 `F.conv2d` |
| B11 | 低 | 3 个文件 | `gr_suppression_ratio` 重复实现 | 修复：P4.5 和 P5 从 `src.training.field_metrics` 导入 |
| B12 | 低 | `field_prior_attention.py` | float32 下 `1e-10` eps 太小 | 修复：`clamp_min(eps)` 且 eps=1e-8 |
| B13 | 低 | `p5_full_eval.py` | checkpoint 只存 state_dict——不可恢复 | 修复：完整 checkpoint（model+optimizer+scheduler+config） |

### 遗留问题（不阻塞运行）

- **R4**: Noisier2Noise 在 field noise 数据上也叠加高斯噪声（std=0.05）→ 训练信号偏向高斯去噪。论文中作为局限性说明。
- **R5**（原 B8）: `MixedNoiseGenerator` 线性事件几乎无倾角（斜率计算错误）。优先级低——Mixed noise 不是主线。
- **E2**: `compute_fk_loss` 对 `x-pred`（相对加噪版本残差）而非 `y-pred`（相对原始噪声残差）计算。理论细节，论文中注明。

---

## 3. 阶段 3.5 — Early Fusion 失败机理分析

### 目标

**理解 FK/Dip 通道拼接为什么降低性能**（机理，不是相关性）。

### 输入

- P3 checkpoint: `experiments/a_validation/{gaussian,mixed,field}_amplitude_rep0/checkpoint_best.pt`
- P3 checkpoint: `experiments/a_validation/{gaussian,mixed,field}_amplitude_fkdip_rep0/checkpoint_best.pt`
- 测试 patch: `data/patches/marmousi_gaussian/test/`（至少 20 个）

### 运行

```bash
python -m src.experiments.p35_mechanism_analysis
```

### 产出（`experiments/p35_analysis/`）

| 文件 | 内容 |
|------|------|
| `feature_distribution.pdf` | 特征分布直方图：Amplitude-only vs FK+Dip |
| `frequency_response.pdf` | 编码器频率响应 + 比率 |
| `attention_entropy.pdf` | 通道注意力集中度对比 |
| `results.json` | 全部指标（mean_shift_ratio, spectral_correlation, attention_entropy_delta） |

### 判断标准（预设）

| 指标 | 阈值 | 含义 |
|------|------|------|
| `mean_shift_ratio` | > 0.3 | FK/Dip 显著扭曲特征分布 |
| `spectral_correlation` | < 0.9 | FK/Dip 改变编码器频率响应 |
| `attention_entropy_delta` | > 0 | FK/Dip 稀释注意力特异性 |

P3.5 无条件门槛——它是分析，不是筛选。无论结果如何，都为 P4 论文讨论提供机理支撑。

---

## 4. 阶段 4 — Attention 机制筛选

### 目标

**哪种先验注入方式有效？**（A: Dip Bias, B: FK Mask, C: FiLM）

### 固定条件

- Restormer 骨干（dim=48）
- Noisier2Noise 自监督训练
- L_recon only（不加物理 loss）
- Marmousi + Gaussian 噪声
- 40 epochs, seed=42

### 唯一变量

- 先验注入方式：Baseline / A / B / C

### 运行

```bash
python -m src.experiments.p4_screening
```

### 产出: `experiments/p4_screening/results.json`

### 筛选指标（预设，不可改）

```
复合分数 = 0.4 × (1 - val_loss/10) + 0.3 × FK_suppression + 0.3 × Deep_coherence
```

### GO① 标准（预设，不可改）

**至少一个候选的 `composite_score` > Baseline 的 `composite_score`。**

- ✅ 通过 → 将最佳候选推进 P4.5
- ❌ 不通过 → **停止，不进入 P4.5**。重新设计注入机制。

### 预计耗时

单 GPU 约 2-4 小时（4 模型 × 40 epochs）。

---

## 5. 阶段 4.5 — 物理 Loss 筛选

### 目标

**哪些物理 loss 项真正有效？**（L_FK, L_deep, L_coherence）

### 前置条件

- [ ] P4 完成，已确定最佳 Attention

### 固定条件

- Restormer 骨干（dim=48）
- P4 最佳 Attention
- Noisier2Noise 自监督训练
- Marmousi + Field 噪声
- 40 epochs, seed=42

### 唯一变量

Loss 组合（递进式，6 种配置）：

```
L_recon only (baseline)
+L_FK       (λ=0.1)
+L_deep     (λ=0.5)
+L_coherence (λ=0.05)
+L_FK+L_deep (λ=0.1, 0.5)
FULL         (λ=0.1, 0.5, 0.05)
```

### 运行

```bash
# 自动从 P4 结果读取最佳 Attention：
python -m src.experiments.p45_loss_screening

# 或手动指定：
python -m src.experiments.p45_loss_screening --attention B
```

### 产出: `experiments/p45_screening/results.json`

### 筛选指标（预设）

```
复合分数 = 0.4 × (1 - val_loss/10) + 0.3 × FK_suppression + 0.3 × Deep_coherence
```

### GO② 标准（预设，不可改）

**以下 3 项中至少 2 项优于 L_recon-only baseline**：

1. `fk_suppression` ↑
2. `deep_coherence` ↑
3. `composite_score` ↑

- ✅ 通过 → 将最佳 Loss 组合推进 P5
- ❌ 不通过 → **简化 loss 到最优单项。不使用 FULL。**

### 预计耗时

单 GPU 约 3-5 小时（6 配置 × 40 epochs）。

---

## 6. 阶段 5 — 最终模型验证

### 前置条件

- [ ] P4 完成 → 最佳 Attention（如 "B"）
- [ ] P4.5 完成 → 最佳 Loss（如 "+L_FK+L_deep"）
- [ ] 野外测试数据就绪（F3 或等效数据）

### 目标

最终模型的完整评估。不是筛选——只做验证。

### 运行

```bash
# 自动从 P4/P4.5 结果读取最佳配置：
python -m src.experiments.p5_full_eval

# 或手动指定：
python -m src.experiments.p5_full_eval --attention B --loss FULL --epochs 200
```

### 8 项实验

| # | 实验 | 指标 | 数据 |
|---|------|------|------|
| 1 | 面波压制 | FK 锥区能量衰减率 | 合成测试集 |
| 2 | 反射保护 | 非面波区域能量保持率 | 合成测试集 |
| 3 | 面波泄漏 | 残差剖面中面波残余能量比 | 合成测试集 |
| 4 | 深度分段 PSNR | 浅(0-30%)/中(30-60%)/深(60-100%) | 合成测试集 |
| 5 | 同相轴连续性 | Semblance/相干性保持率 | 合成测试集 |
| 6 | 鲁棒性 | 不同 SNR [-3,0,5,10,20] dB 下 PSNR | 合成测试集（变噪声） |
| 7 | Progressive Integration | Baseline→+Attn→+L_FK→+L_deep→+L_coh→Full | 合成测试集 |
| 8 | 可视化 | Input / FK / Pred / Residual 四面板 | 合成 + 野外 |

### 产出

| 文件 | 内容 |
|------|------|
| `experiments/p5/results.json` | 全部指标（mean ± std） |
| `experiments/p5/progressive_integration.pdf` | 消融曲线 |
| `experiments/p5/best_model.pt` | 完整 checkpoint（可恢复） |

### Baseline 对比（预设列表）

所有 baseline 用相同数据/epochs/seed 跑一次：

| Baseline | 类型 | 实现 |
|----------|------|------|
| f-k 滤波 | 经典 | `scipy.fft` |
| Curvelet 变换 | 经典 | `pycurvelet` 或等效 |
| DnCNN | 监督 | PyTorch |
| Restormer（自监督） | 深度 | 我们的代码（P4 baseline） |
| Noise2Self | 自监督 | 自定义 mask 策略 |
| Noise2Void | 自监督 | 自定义 mask 策略 |
| Liu/Birnie 盲扇网络 (2024) | 自监督 | 需要忠实复现 |

**注意**: Noise2Self、Noise2Void、Blind Fan 需要额外的实现工作，当前代码库中不存在。预算 1-2 周。

### 预计耗时

- 最终模型: ~6-8 小时（200 epochs × Restormer）
- Progressive Integration: ~30 小时（5 模型 × 200 epochs）
- Baselines: 差异大（f-k/Curvelet 几分钟；DL 方法各数小时）

---

## 7. 野外数据评估（无 Ground Truth）

野外数据（F3 或等效）无 PSNR。仅使用以下无监督指标：

| 指标 | 含义 |
|------|------|
| `gr_suppression_ratio` | FK 锥区能量衰减 |
| `reflection_preservation` | 非面波区域能量保持 |
| `semblance` (lateral_coherence) | 道间连续性 |
| `residual_energy_ratio` | 去除能量占比 |
| `energy_spectrum_similarity` | 频谱保持度 |

全部可通过 `src.training.field_metrics.evaluate_field_sample()` 获取。

---

## 8. 可重复性检查清单

**每次运行实验前确认**：

- [ ] 创建模型前调用 `set_global_seed(seed)`
- [ ] DataLoader 使用 `generator=torch.Generator().manual_seed(seed)`
- [ ] `torch.backends.cudnn.deterministic = True`
- [ ] `torch.backends.cudnn.benchmark = False`
- [ ] AMP 已启用（调试时可以关闭）
- [ ] Gradient clipping `max_norm=0.5`
- [ ] Checkpoint 保存完整状态（model + optimizer + scheduler + config）
- [ ] 验证使用 `model.eval()` + `torch.no_grad()`
- [ ] 所有指标在 CPU numpy 上计算（不用 GPU tensor，避免设备差异）

### 种子表

| 阶段 | 种子 |
|------|------|
| P3 | 42, 123, 789 |
| P4 | 42 |
| P4.5 | 42 |
| P5（最终） | 42, 43, 44 |
| P5（baselines） | 42, 43, 44 |

---

## 9. 论文声明 — 证据映射

| 声明 | 阶段 | 当前状态 | 最低标准 |
|------|------|---------|---------|
| C1: Physics-guided Prior Injection | P4 | **假设 Hypothesis** | ≥1 候选在复合分数上超过 Baseline（P4 GO①） |
| C2: Physics-aware Self-supervised Loss | P4.5 | **假设 Hypothesis** | ≥2 指标优于 L_recon-only（P4.5 GO②） |
| C3: Early Fusion 系统性失败 | P3 | **已验证 Verified** | 36 实验, p=3.5×10⁻¹³ ✓ |

### 当前不能声称的结论

- "FK/Dip 先验是有用的" → 等 P4 通过
- "物理 loss 能改善去噪" → 等 P4.5 通过
- "我们的方法优于 baselines" → 等 P5 完成
- "Attention 级注入 > 输入级融合" → 等 P4 通过

### 审稿人可能提出的问题（请提前准备回答）

1. **为什么 Field noise 的 PSNR 比 Gaussian 高？** → 准备逐区域 PSNR 分解。如果是因为噪声 std 归一化导致，论文中承认局限性。

2. **你怎么知道 FK/Dip 在输入上计算和在特征上计算有区别？** → B1 修复确保了物理意义。论文中建议加入消融：对比 input-FK vs feature-FK。

3. **40 epoch 的筛选足够吗？** → 解释：筛选是为了排序，不是为了最终数值。P5 用 200 epochs。引用学习曲线收敛速度。

4. **15 个测试 patch 够吗？** → 对 5-9 dB 的效应量来说够（SEM ~0.26 dB）。对 < 1 dB 的效应量不够。论文中承认局限性。

5. **Field noise 3.7 dB 增益的来源是什么？** → 需要消融实验（噪声统计特性 vs 噪声强度 vs 数据多样性）才能归因。在消融完成前，只能报告现象，不能宣称归因。

---

## 10. 执行顺序

```bash
# 步骤 1: P3.5 — 机理分析（不需训练，用现有 checkpoint）
python -m src.experiments.p35_mechanism_analysis

# 步骤 2: P4 — Attention 筛选（4 模型 × 40 epochs）
python -m src.experiments.p4_screening

# 步骤 3: 检查 P4 结果。如果通过 GO①：
#         更新 experiments/manifest.csv

# 步骤 4: P4.5 — Loss 筛选（自动读取 P4 最佳 Attention）
python -m src.experiments.p45_loss_screening

# 步骤 5: 检查 P4.5 结果。如果通过 GO②：
#         更新 experiments/manifest.csv

# 步骤 6: P5 — 完整评估（自动读取 P4+P4.5 最佳配置）
python -m src.experiments.p5_full_eval --epochs 200
```

---

## 11. 数据重建说明

如果需要重建 field noise 数据（修复 B4）：

`FieldNoiseGenerator` 应该生成多样化的噪声 patch，而非一个填充 patch。

**推荐方案（patch 级）**: 不在全截面级别生成 field noise。在数据集构建时，为每个训练 patch 从 noise bank 中独立采样不同的噪声 patch。

**备选方案（截面级）**: 将多个 noise bank patch 拼贴覆盖全截面，在边界处随机混合。

**建议**: 方案一更简单且无伪影。修改 `build_noisy_variants` 跳过截面级 field noise 生成，改为在 `DenoisingDataset.__getitem__` 中按 patch 应用 field noise。

---

## 12. 修改文件清单

| 文件 | 修复内容 |
|------|---------|
| [src/models/field_prior_attention.py](src/models/field_prior_attention.py) | B1, B10, B12 — 新增 `PriorGuidedRestormer` 包装器，FK/Dip 从原始输入计算一次 |
| [src/models/field_consistent_denoiser.py](src/models/field_consistent_denoiser.py) | B1 — 更新为使用 `build_candidate_model` |
| [src/experiments/p4_screening.py](src/experiments/p4_screening.py) | B2, B9 — 复合分数 + 种子控制 + FK/deep 指标 |
| [src/experiments/p35_mechanism_analysis.py](src/experiments/p35_mechanism_analysis.py) | B3 — 真实 FK/Dip 替代零填充 |
| [src/experiments/p45_loss_screening.py](src/experiments/p45_loss_screening.py) | B7, B11 — AMP+clipping+scheduler + 自动检测 P4 结果 |
| [src/experiments/p5_full_eval.py](src/experiments/p5_full_eval.py) | B6, B11, B13 — 深度分区修正 + 完整 checkpoint + 自动检测 P4/P4.5 结果 |
| [docs/negative_results.md](docs/negative_results.md) | 审计记录 |
| [lab.md](lab.md) | **本文件** — 详细实验方案 |
