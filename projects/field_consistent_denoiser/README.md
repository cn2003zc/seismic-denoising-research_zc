# 基于波场物理先验的自监督面波压制与深层弱信号保护

> 当前 README 是**实验修复与后续执行方案**，不是论文结论稿。  
> 本项目当前最重要的任务不是继续堆模型，而是先修复数据、训练目标和实验定义中的漏洞，确保后续实验产生的结果可以被解释、复现和投稿。

---

## 0. 项目目标

本项目研究的问题是：

> 在自监督框架下，如何利用波场物理先验（FK 频谱、局部倾角、横向相干性）提升地震数据中的面波（ground-roll）压制效果，同时保护深层弱反射信号？

核心痛点：

1. 面波通常低频、低速、高振幅，在时间-空间域中与反射信号混叠。
2. 传统 f-k 滤波依赖硬阈值，容易误伤反射波，尤其是深层弱反射。
3. 纯数据驱动的自监督去噪方法缺少物理约束，容易学到“重建 noisy input”，而不是真正分离面波。
4. FK、Dip、Coherence 等物理属性看似有用，但如何进入网络需要实验验证，不能凭直觉断言。

---

## 1. 当前审查结论

### 1.1 当前不能直接跑 P4/P5

经过代码和数据审查，旧版 `marmousi_field` 曾存在严重尺度异常；目前已用 patch-level normalized field noise 重建，并已写入 manifest。后续仍需按 `EXPERIMENT_PLAN_AUDITED.md` 的 GO/NO-GO 顺序执行，不能跳过 P3/P4/P4.5 的筛选直接写 P5 结论。

主要问题如下：

| 编号 | 严重程度 | 问题 | 证据位置 | 影响 |
|---|---|---|---|---|
| I1 | 已修复 | 旧 `marmousi_field` 数据尺度异常，noise std 约 2000，而 clean std 约 1；当前已重建为 target_std=0.1 | `experiments/data_audit/after_rebuild_check.json` | 后续实验可使用重建后的 field patches，但旧结果需要复核 |
| I2 | 致命 | 当前本地数据与已有 P3 结果不一致 | `experiments/a_validation/all_results.json` vs 当前 `data/patches/marmousi_field/` | 不能把已有结果视为当前代码和数据可复现结果 |
| I3 | 已修复 | `data/patches/manifest.json` 原先没有记录 `marmousi_field`；当前已记录 `field_noise_rebuild` | `data/patches/manifest.json` | provenance 已恢复，仍需保留审计记录 |
| I4 | 严重 | P4 代码实际是 noisy→clean 监督训练，不是 README 原先写的 Noisier2Noise 自监督 | `src/experiments/p4_screening.py` | P4 不能证明“自监督框架下 Attention 有效” |
| I5 | 已修复 | P4 旧默认使用 `marmousi_gaussian`；当前默认和推荐命令均使用 `marmousi_field` | `src/experiments/p4_screening.py` | 后续 P4 可在 field-noise 数据上筛选 |
| I6 | 严重 | FK prior 是 FK 域图，但代码把它当 t-x 空间图做 gate | `src/models/field_prior_attention.py` | FK attention 的物理语义不成立 |
| I7 | 严重 | P4.5/P5 的 Noisier2Noise 目标会复原带面波的 noisy patch，而不是去除面波 | `src/experiments/p45_loss_screening.py`, `src/experiments/p5_full_eval.py` | 主训练目标与面波压制目标冲突 |
| I8 | 中等 | `L_FK` 用 `x - pred`，在当前 N2N 设置下主要约束额外高斯噪声残差 | `src/training/physics_losses.py` | FK loss 不能有效约束原始面波 |
| I9 | 已修复 | Candidate C 的 FiLM 已改为 `(1 + gamma) * x + beta` | `src/models/field_prior_attention.py` | Candidate C 不再因实现被人为削弱 |
| I10 | 中等 | P3.5 的 attention entropy 不是实际 attention matrix 的 entropy，而是 channel std proxy | `src/experiments/p35_mechanism_analysis.py` | 论文不能写成“attention entropy 证明” |

---

## 2. Evidence First 原则

本项目后续所有结论必须按以下链条产生：

```text
数据可追溯
  ↓
实验变量可控
  ↓
训练目标与研究问题一致
  ↓
评价指标能回答问题
  ↓
统计分析
  ↓
结论
```

禁止：

- 因为 FK/Dip “看起来物理合理”就说它有效。
- 因为某个指标升高就说“面波压制更好”，除非反射保护指标也没有下降。
- 因为 P3 里 Early Fusion 失败，就直接断言 Attention 注入一定更合理。
- 因为 field noise 训练结果高，就说“field-consistent noise modeling 有效”，除非噪声强度、数据量、统计结构被控制。

---

## 3. 修复总路线

后续工作分为两个阶段：

```text
阶段 A：先修复实验基础
  A1 数据重建与归一化
  A2 结果可复现性检查
  A3 明确 P4/P4.5/P5 的训练范式
  A4 修复模型实现问题
  A5 修复评价指标和 GO/NO-GO 标准

阶段 B：再运行后续实验
  B1 P3 复核
  B2 P3.5 机理分析
  B3 P4 Attention 筛选
  B4 P4.5 Loss 筛选
  B5 P5 完整评估
  B6 Baseline 和统计检验
```

**核心纪律**：  
阶段 A 未完成前，不运行 P4/P4.5/P5；否则结果无法解释。

---

# 阶段 A：修复步骤

---

## A1. 重建 field noise 数据

### 为什么要做

历史版本的 `marmousi_field` 数据明显异常。审查发现：

- `clean std ≈ 1`
- `field noise std ≈ 2000`
- `marmousi_field` noisy-vs-clean PSNR ≈ `-46.85 dB`

而已有 P3 结果中 field 模型 PSNR ≈ `42 dB`。这说明旧的本地 field 数据和已有实验结果不是同一个数据状态。

目前该问题已经通过 `scripts/rebuild_field_noise_patches.py` 重建修复，审计结果保存在 `experiments/data_audit/after_rebuild_check.json`。但是历史 P3/P4/P5 结果仍不能直接当作当前数据状态下的证据，必须按后续步骤复跑。

### 怎么做

#### 方案 A1-1：patch-level field noise 注入（推荐）

不要先生成一个 1024×512 的 field-noise 大剖面，再切 patch。  
改为在 patch 级别直接注入 noise bank 中的 field noise。

具体做法：

1. 读取 clean Marmousi patch：

```text
data/patches/marmousi_clean/{train,val,test}/patch_xxxxx.npz
```

2. 从 `data/f3/noise_bank.npy` 中采样一个 128×128 field noise patch。

3. 对 field noise 做标准化：

```python
noise = noise - noise.mean()
noise = noise / (noise.std() + 1e-8)
noise = noise * target_std
```

推荐 `target_std = 0.1`，与 Gaussian noise 强度一致。

4. 构造：

```python
amplitude = clean + noise
```

5. 保存到：

```text
data/patches/marmousi_field/{train,val,test}/patch_xxxxx.npz
```

每个 `.npz` 至少包含：

```text
amplitude
clean
noise
meta
```

6. 在 `meta` 中写入：

```text
noise_type = field_patch_normalized
noise_source = data/f3/noise_bank.npy
target_noise_std = 0.1
seed = ...
```

### 通过标准

重建后必须满足：

| 检查项 | 通过标准 |
---|---|
 clean patch std | 大约 0.5-1.5 |
 noise patch std | 约 0.1 |
 noisy patch std | 与 clean 同量级，不应到几百/几千 |
 noisy-vs-clean PSNR | 应与 Gaussian/Mixed 同一量级，不能是负几十 dB |
 manifest | 必须记录 `marmousi_field` |

### 产出

```text
data/patches/marmousi_field/
data/patches/manifest.json
experiments/data_audit/field_noise_stats.json
experiments/data_audit/field_noise_examples.pdf
```

---

## A2. 修复数据 manifest 和 provenance

### 为什么要做

历史版本的 `data/patches/manifest.json` 没有记录 `marmousi_field`，但目录存在，说明当时数据来源不可追踪。当前 manifest 已写入 `field_noise_rebuild`，后续如果重新处理数据，仍必须保持这类 provenance 记录。

投稿时，审稿人会问：

- field noise 是怎么来的？
- 是否归一化？
- 随机种子是什么？
- train/val/test 是否泄漏？

没有 manifest，实验不可复现。

### 怎么做

更新 `data/patches/manifest.json`，至少包含：

```json
{
  "marmousi_shape": [1024, 512],
  "patch_size": [128, 128],
  "stride": 64,
  "seed": 42,
  "splits": {
    "train": "...",
    "val": "...",
    "test": "..."
  },
  "configs": [
    "marmousi_clean",
    "marmousi_gaussian",
    "marmousi_mixed",
    "marmousi_field"
  ],
  "noise": {
    "gaussian": {"std": 0.1},
    "mixed": {"std": "..."},
    "field": {
      "source": "data/f3/noise_bank.npy",
      "normalization": "per_patch_zero_mean_unit_std_then_scale",
      "target_std": 0.1
    }
  }
}
```

### 通过标准

任意实验脚本只要读取 manifest，就能知道当前数据如何生成。  
不能再依赖“我记得这个目录是怎么来的”。

---

## A3. 明确 P4 的实验范式

### 当前问题

README 原先写：

```text
P4: Restormer + Noisier2Noise + L_recon
```

但代码实际是：

```python
train_ds = DenoisingDataset(train_noisy, train_clean)
```

这是监督学习，不是自监督。

### 为什么要修

如果 P4 是监督实验，它只能回答：

> 在有 clean target 的受控条件下，哪种 prior injection 机制更有潜力？

它不能回答：

> 在自监督条件下，Attention 注入是否有效？

这两个问题完全不同。

### 推荐做法

将 P4 明确定义为：

> **监督受控筛选实验**，用于比较 A/B/C 三种注入机制的相对潜力，不作为最终自监督结论。

也就是说，P4 不再假装自监督。  
最终自监督有效性由 P5 验证。

### 修改要求

1. 修改 `p4_screening.py` 注释和 README：

```text
P4 = supervised controlled screening
```

2. P4 数据必须使用结构化 ground-roll/field noise，不再默认 Gaussian：

```python
noise_type = "marmousi_field"
```

3. P4 评价指标必须包含：

```text
PSNR / GR_suppression / reflection_preservation / deep_PSNR / coherence
```

### 通过标准

P4 结论只能写成：

> 在监督受控筛选中，Candidate X 显示出比 baseline 更好的综合指标，因此进入自监督 P5 验证。

不能写成：

> Candidate X 已证明在自监督框架下有效。

---

## A4. 重新定义 FK Attention

### 当前问题

当前 `compute_fk_prior(x)` 输出的是 FK 域图，坐标轴是：

```text
frequency × wavenumber
```

但代码后续把它当成：

```text
time × space
```

去做 spatial gate。这是物理错位。

### 为什么要修

FK 域中的一个点表示某个频率-波数组合的能量，不对应原始地震图中的某个像素位置。  
所以不能直接说：

> FK 图上这个位置高，所以 t-x 空间这个位置要被 mask。

这是目前 Candidate B 最大的物理漏洞。

### 可选修复路线

#### 路线 A4-1：FK 只做全局/通道调制（推荐，最小改动）

将 FK prior 从空间 gate 改为全局 descriptor：

```python
fk = compute_fk_prior(x)
fk_desc = global_pool(fk)
gate = MLP(fk_desc)
feature = feature * gate
```

物理含义：

> 当前 patch 的 FK 结构表明面波强弱，从而调节通道响应强度。

优点：

- 不再错误地把 FK bin 当空间像素。
- 改动小。
- 容易解释。

缺点：

- 不能提供空间位置级别 mask。

#### 路线 A4-2：FK mask 只在频域分支中使用

建立一个频域分支：

```text
x(t,x) → FFT → FK mask → inverse FFT / spectral feature → fusion
```

优点：

- 物理最干净。

缺点：

- 改动大。
- 超出当前“最小修改”原则。

#### 路线 A4-3：FK 只用于 loss，不用于 attention

保留 Dip attention，取消 FK attention。  
FK 只用于 `L_FK`。

优点：

- 最保守。

缺点：

- C1 中 “FK attention” 贡献需要降级。

### 当前推荐

先采用 **A4-1**：

```text
FK → patch-level/channel-level modulation
Dip → spatial attention bias
Coherence → evaluation/loss
```

### 通过标准

论文中表述必须改成：

> FK prior is used as a spectral descriptor to modulate channel responses.

不能写成：

> FK prior provides a spatial attention mask.

---

## A5. 修复 Candidate C 的 FiLM 实现

### 当前问题

当前代码：

```python
return gamma * x + beta
```

其中：

```python
gamma = tanh(gamma) * 0.1
```

这会把原始特征压缩到约 10% 以内。

### 为什么要修

FiLM 的常见形式是：

```python
y = (1 + gamma) * x + beta
```

`gamma` 表示相对缩放，而不是直接替代主特征幅度。

### 怎么做

修改为：

```python
return (1.0 + gamma) * x + beta
```

### 通过标准

Candidate C 不能因为实现 bug 被人为削弱。  
P4 中 A/B/C 的比较才公平。

---

## A6. 修复 P4.5/P5 的训练目标

### 当前问题

当前自监督数据对：

```python
p = noisy patch
x = p + gaussian_noise
y = p
```

这会训练模型从 “更 noisy 的 patch” 还原到 “原 noisy patch”。  
如果 `p` 本身包含 ground-roll，那么模型会学习保留 ground-roll。

### 为什么要修

普通 Noisier2Noise 可以去除额外加入的随机噪声，但不能自动去除原始 coherent ground-roll。  
面波是结构化噪声，不能简单依赖 `x=p+gaussian, y=p`。

### 推荐修复路线

#### 路线 A6-1：Blind-prior masking 自监督（推荐）

构造输入时，不是加高斯噪声，而是 mask 掉疑似面波相关区域/方向：

```text
input = masked(noisy)
target = noisy
```

关键是 mask 必须破坏 ground-roll 的相干性，使网络不能复制面波。

可以参考：

- Liu/Birnie blind-fan mask
- 但本项目使用 Dip/FK 先验生成 mask 或权重

训练目标：

```text
网络从被破坏面波相干性的输入恢复数据
但由于面波路径被遮挡，网络更倾向于恢复反射结构
```

#### 路线 A6-2：监督筛选 + 野外无监督评估

如果暂时不实现新的自监督 mask，P4/P5 可以先作为监督受控实验做完。  
但论文中必须明确：

> 当前结果是 supervised controlled validation，不是 final self-supervised claim。

### 当前推荐

短期：

```text
P4 保留监督筛选
P4.5 暂停
P5 暂停
```

中期：

```text
实现 blind-prior masking 后，再恢复 P4.5/P5 自监督实验
```

---

## A7. 修复 L_FK 的作用对象

### 当前问题

代码：

```python
residual = x - pred
```

在当前 Noisier2Noise 设置下，`x` 是额外加高斯噪声后的输入。  
因此 `x - pred` 主要包含额外高斯噪声，而不是原始 ground-roll。

### 为什么要修

`L_FK` 的目标应该约束：

> 模型去掉的部分是否包含面波能量。

如果 residual 定义错了，loss 就不会优化正确目标。

### 怎么做

根据训练范式选择 residual：

#### 如果是监督训练

```python
residual = input_noisy - pred
```

这里 `input_noisy` 是原始带面波输入，`pred` 是去噪输出。

#### 如果是 blind-prior masking 自监督

需要定义：

```python
residual = original_noisy - pred
```

而不是：

```python
masked_input - pred
```

### 通过标准

`L_FK` 必须作用在“被模型移除的成分”上，而不是作用在额外构造噪声上。

---

## A8. 修复 P5 loss 映射

### 当前问题

P4.5 可能输出：

```text
+L_FK+L_deep
+L_coherence
FULL
```

但 P5 只识别部分 loss 名称。  
如果 P4.5 最优是 `+L_FK+L_deep`，P5 会 fallback 到 `FULL`。

### 怎么做

在 `p5_full_eval.py` 中补全：

```python
loss_cfgs = {
    "L_recon_only": {"lambda_fk": 0, "lambda_deep": 0, "lambda_coh": 0},
    "+L_FK": {"lambda_fk": 0.1, "lambda_deep": 0, "lambda_coh": 0},
    "+L_deep": {"lambda_fk": 0, "lambda_deep": 0.5, "lambda_coh": 0},
    "+L_coherence": {"lambda_fk": 0, "lambda_deep": 0, "lambda_coh": 0.05},
    "+L_FK+L_deep": {"lambda_fk": 0.1, "lambda_deep": 0.5, "lambda_coh": 0},
    "FULL": {"lambda_fk": 0.1, "lambda_deep": 0.5, "lambda_coh": 0.05}
}
```

### 通过标准

P5 必须严格使用 P4.5 选出的 loss，不能 silently fallback。

---

## A9. 修复 P3.5 的表述

### 当前问题

`p35_mechanism_analysis.py` 中的 attention entropy 不是实际 attention entropy，而是 channel activation std proxy。

### 怎么做

有两个选择：

#### 选择 A：改代码，提取真实 MDTA attention matrix

需要修改 `MDTA.forward()`，允许返回 attention：

```python
out, attn = self.attn(x, return_attention=True)
```

然后计算：

```python
entropy = -sum(attn * log(attn))
```

#### 选择 B：不改代码，改表述

将 “attention entropy” 全部改为：

```text
channel activation dispersion proxy
```

### 当前推荐

先选择 B。  
不要为了机理分析大改 backbone。

### 通过标准

论文中不能写：

> Attention entropy increased.

只能写：

> A proxy based on channel activation dispersion suggests less concentrated feature usage.

---

# 阶段 B：后续实验步骤

---

## B1. 数据审计实验

### 目的

确认重建后的数据满足实验条件。

### 为什么要做

如果数据强度不一致，后面所有“噪声类型差异”都会混入噪声强度变量。

### 怎么做

对以下数据分别统计：

```text
marmousi_clean
marmousi_gaussian
marmousi_mixed
marmousi_field
f3_field
```

统计指标：

```text
amplitude mean/std/min/max
noise mean/std/min/max
noisy-vs-clean PSNR
FK cone energy ratio
coherence
```

### 通过标准

| 项目 | 标准 |
---|---|
 Gaussian noise std | 约 0.1 |
 Mixed noise std | 需记录；若与 Gaussian 差异大，需要归一化或单独说明 |
 Field noise std | 约 0.1 |
 Field noisy-vs-clean PSNR | 与 Gaussian/Mixed 同量级 |
 train/val/test | 空间区域无重叠 |

### 产出

```text
experiments/data_audit/data_stats.csv
experiments/data_audit/fk_examples.pdf
experiments/data_audit/noisy_clean_examples.pdf
```

---

## B2. 复核 P3：Early Fusion 是否仍然失败

### 目的

在修复后的数据上重新验证 P3。

### 为什么要做

当前 P3 结果与本地数据不一致。  
如果 field 数据重建后结果发生变化，原来的 P3 结论必须更新。

### 实验设计

固定：

```text
Backbone = Restormer
Training = supervised noisy→clean
Epochs = 200
Seeds = 42, 123, 789
```

变量：

```text
Noise type: Gaussian / Mixed / Field
Input representation: Amplitude / +FK / +Dip / +FK+Dip
```

共：

```text
3 × 4 × 3 = 36 runs
```

### 评价指标

```text
PSNR
SSIM
FK correlation
Deep PSNR
GR suppression
Reflection preservation
```

### 统计分析

使用 two-way ANOVA：

```text
Factor A: noise type
Factor B: input representation
Interaction: noise × representation
```

### 通过标准

如果 Early Fusion 仍然显著下降：

```text
C3 = Verified
```

如果 Early Fusion 不再下降：

```text
C3 降级，原叙事重写
```

---

## B3. P3.5：Early Fusion 失败机理分析

### 目的

解释 P3 中 Early Fusion 失败的可能机制。

### 为什么要做

P3 只能说明 Early Fusion 下降，不能说明为什么下降。  
P3.5 用于连接 P3 和 P4。

### 怎么做

使用 P3 的 checkpoint，不新训练。

比较：

```text
Amplitude-only model
FK+Dip Early Fusion model
```

分析维度：

1. feature distribution shift
2. frequency response shift
3. channel activation dispersion proxy

### 注意

第三项不能叫 attention entropy，除非代码提取真实 attention matrix。

### 产出

```text
experiments/p35_analysis/results.json
experiments/p35_analysis/feature_distribution.pdf
experiments/p35_analysis/frequency_response.pdf
experiments/p35_analysis/channel_dispersion_proxy.pdf
```

---

## B4. P4：Attention / Prior Injection 筛选

### 目的

回答：

> 在监督受控条件下，哪种 prior injection 机制最值得进入后续自监督实验？

### 为什么要做

P3 已经测试了 input-level fusion。  
P4 测试 feature/attention-level injection。

### 实验定位

P4 是：

```text
supervised controlled screening
```

不是最终自监督结论。

### 固定条件

```text
Dataset = 修复后的 marmousi_field
Backbone = Restormer
Training = noisy→clean supervised
Loss = L1
Epochs = 40
Seed = 42
```

### 变量

```text
Baseline: no prior
A: Dip spatial bias
B: FK channel/global modulation
C: FK+Dip FiLM modulation
```

### 指标

```text
val_loss
PSNR
GR_suppression
reflection_preservation
deep_PSNR
coherence
runtime
```

### GO/NO-GO

至少一个候选同时满足：

1. composite score > baseline
2. reflection preservation 不低于 baseline
3. runtime overhead 不超过 2× baseline

否则：

```text
不进入 P4.5/P5
记录 negative result
```

---

## B5. P4.5：Loss 筛选

### 前提

只有当 P4 通过后才运行 P4.5。

### 目的

回答：

> 在选定的 prior injection 下，哪些物理 loss 真正有帮助？

### 为什么要做

物理 loss 看起来合理，但可能与重建目标冲突。  
必须单项测试，不能直接上 FULL。

### 实验设计

固定：

```text
Attention = P4 最佳
Dataset = 修复后的 marmousi_field
Training target = 修复后的自监督目标或监督受控目标
Epochs = 40
Seed = 42
```

变量：

```text
L_recon_only
+L_FK
+L_deep
+L_coherence
+L_FK+L_deep
FULL
```

### 指标

```text
GR_suppression
reflection_preservation
deep_PSNR / deep_coherence
coherence
val_loss
```

### GO/NO-GO

最佳 loss 组合必须满足：

1. GR_suppression 提升
2. reflection_preservation 不下降
3. deep metric 不下降

如果只提升 GR_suppression 但伤反射：

```text
不能进入 P5
```

---

## B6. P5：最终完整评估

### 前提

只有当 P4 和 P4.5 都通过后才运行。

### 目的

验证最终模型是否真的优于 baseline。

### 实验设计

模型：

```text
Final = P4 最佳 prior injection + P4.5 最佳 loss
```

训练：

```text
Epochs = 200
Seeds = 42, 43, 44
```

数据：

```text
Synthetic Marmousi field-noise test set
F3 field test set
```

### 必须包含的 baseline

最低限度：

```text
f-k filtering
Restormer supervised baseline
Restormer self-supervised baseline
```

建议补充：

```text
Curvelet
DnCNN
Noise2Void
Liu/Birnie blind-fan network
```

### 指标

合成数据：

```text
PSNR
SSIM
GR_suppression
reflection_preservation
deep_PSNR
coherence
residual FK energy
```

野外数据：

```text
GR_suppression
reflection_preservation proxy
semblance/coherence
residual analysis
FK spectrum comparison
visual inspection
```

### 统计分析

对 3 个 seed 报告：

```text
mean ± std
paired test / bootstrap confidence interval
effect size
```

### 通过标准

最终模型必须至少满足：

1. GR_suppression 显著优于 baseline
2. reflection_preservation 不显著下降
3. deep_PSNR 或 deep coherence 不下降
4. visual residual 中没有明显反射泄漏

---

## B7. Progressive Integration 消融

### 目的

证明每个组件的增益可归因。

### 为什么要做

如果只比较 Final vs Baseline，不知道提升来自哪里。

### 实验顺序

```text
Baseline
  ↓
+Prior Injection
  ↓
+L_FK
  ↓
+L_deep
  ↓
+L_coherence
  ↓
Full
```

每一步只增加一个组件。

### 指标

每一步记录：

```text
PSNR
GR_suppression
reflection_preservation
deep_PSNR
coherence
runtime
```

### 解释规则

如果某一步提升 GR_suppression 但降低 reflection_preservation：

```text
该组件不是无条件有效，只能说提高压制但带来信号损伤
```

如果某一步所有指标无提升：

```text
该组件不能作为 contribution
```

---

# 4. 当前可写进论文的结论等级

| 结论 | 当前等级 | 原因 |
---|---|---|
 Early Fusion 在已有 P3 记录中显著下降 | 历史支持，待复跑 | 有结果文件，但数据已重建，需要用当前数据复核 |
 Field noise 训练带来 3.7 dB 增益 | 不可用，待复跑 | 旧 field 数据已修复，历史结果不能直接沿用 |
 FK/Dip 应该进入 Attention 而非输入层 | Hypothesis | P4 尚未可靠验证 |
 FK attention 有效 | Hypothesis | 当前 FK→spatial gate 物理错位 |
 物理 loss 有效 | Hypothesis | P4.5/P5 训练目标尚未修复 |
 自监督面波压制框架有效 | Hypothesis | 最终实验尚未完成 |

---

# 5. 推荐执行顺序

## 第 1 步：修数据

```bash
# 目标：重建 marmousi_field，使 noise std 与 Gaussian 可比
# 输出：data/patches/marmousi_field/ + manifest 更新 + data audit
```

当前本地已经完成一次修复。如果换机器、换数据或重新下载，仍需重新执行并保存审计 JSON。

## 第 2 步：跑数据审计

```bash
# 输出每个 split 的 clean/noise/noisy std、PSNR、FK cone ratio
```

只有通过数据审计，才能进入 P3/P4。

## 第 3 步：复跑 P3

```bash
python -m src.experiments.run_validation
```

目标：确认 Early Fusion 负结果是否仍成立。

## 第 4 步：跑 P3.5

```bash
python -m src.experiments.p35_mechanism_analysis
```

注意：第三项叫 channel dispersion proxy，不叫真实 attention entropy。

## 第 5 步：修 P4 定义后跑 P4

```bash
python -m src.experiments.p4_screening --noise marmousi_field
```

如果脚本还没有 `--noise` 参数，需要先加。

## 第 6 步：P4 通过后再跑 P4.5

```bash
python -m src.experiments.p45_loss_screening --attention <P4_BEST> --noise marmousi_field
```

如果 P4 不通过，不跑 P4.5。

## 第 7 步：P4.5 通过后跑 P5

```bash
python -m src.experiments.p5_full_eval --attention <P4_BEST> --loss <P45_BEST> --epochs 200
```

P5 必须使用 3 个 seed。

---

# 6. 最小代码修复清单

按优先级排序：

| 优先级 | 文件 | 修改 |
---|---|---|
 P0 | `src/data/noise_utils.py` / 数据构建脚本 | field noise 改为 patch-level 归一化注入 |
 P0 | `data/patches/manifest.json` | 记录 `marmousi_field` 来源和归一化 |
 P0 | `src/experiments/p4_screening.py` | 明确 supervised screening；默认 noise 改为 `marmousi_field`；增加 CLI 参数 |
 P0 | `src/models/field_prior_attention.py` | FK 不再作为 t-x spatial gate；改成 channel/global modulation |
 P1 | `src/models/field_prior_attention.py` | Candidate C 改为 `(1 + gamma) * x + beta` |
 P1 | `src/experiments/p45_loss_screening.py` | 修复训练目标；明确 residual 定义 |
 P1 | `src/experiments/p5_full_eval.py` | 补全 loss config 映射 |
 P2 | `src/experiments/p35_mechanism_analysis.py` | 改名 attention entropy 为 channel dispersion proxy，或提取真实 attention |
 P2 | `requirements.txt` / 环境文件 | 明确 PyTorch 安装方式 |

---

# 7. 论文写作纪律

## 现在不能写

```text
Our method proves that FK-guided attention improves self-supervised ground-roll suppression.
```

原因：P4/P5 尚未可靠验证。

## 现在可以写

```text
Preliminary controlled experiments suggest that naive input-level fusion of FK/Dip attributes can degrade denoising performance. This motivates, but does not prove, feature-level prior injection.
```

## 修复并完成 P5 后才可以写

```text
The proposed prior-guided attention improves ground-roll suppression while preserving deep reflections.
```

前提是：

1. P5 指标支持；
2. 统计显著；
3. 反射保护不下降；
4. 野外可视化没有明显信号泄漏。

---

# 8. 项目状态

| 阶段 | 当前状态 | 下一步 |
---|---|---|
 P1 基线复现 | 历史完成 | 暂不作为最终证据 |
 P2 profiling | 有结果 | 降级为描述性分析 |
 P3 Early Fusion | 有历史结果，数据已修 | 复跑确认当前结论 |
 P3.5 机理分析 | 代码有，但表述需修 | 等 P3 复跑后执行 |
 P4 Attention 筛选 | 入口已改为 field-noise supervised screening | P3 复跑后执行 |
 P4.5 Loss 筛选 | 可执行但需谨慎解释 | 等 P4 通过后执行 |
 P5 完整评估 | 暂停 | 等 P4/P4.5 通过 |

---

# 9. 核心提醒

这个项目不是死了。相反，现在的问题很清楚：

1. 先修数据；
2. 再修实验定义；
3. 再修 FK 注入的物理语义；
4. 最后才跑大实验。

如果这些问题不修，跑出来的数字会很热闹，但论文站不住。  
如果按上面的顺序修，项目仍然可以形成扎实的负结果或正结果。
