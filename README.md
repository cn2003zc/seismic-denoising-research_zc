# cn2003zc

这个仓库用于展示我近期围绕 **地震去噪、面波压制、自监督学习和地球物理先验建模** 做过的三个科研代码项目。

仓库只包含适合公开展示的核心代码、实验方案和说明文档，不包含原始数据、训练权重、checkpoint、压缩包和大体积结果文件。

## 项目一：自监督地震面波去除与弱反射保护

路径：

```text
projects/seismic_swp_selfsup
```

定位：

```text
Self-supervised surface-wave / ground-roll attenuation with weak-reflection preservation.
```

核心内容：

- ResUNet-like encoder-decoder
- Haar wavelet 多频带下采样
- 时间轴 / 道向 directional SSM 扫描
- 自监督 f-k 面波区约束
- Hilbert phase consistency
- structure continuity loss
- residual guard
- Utah FORGE 真实炮集实验方案
- Marmousi synthetic ground-roll 有标签辅助实验

主要文档：

```text
projects/seismic_swp_selfsup/README.md
projects/seismic_swp_selfsup/EXPERIMENT_PLAN.md
projects/seismic_swp_selfsup/docs/CODEX_PROJECT_MEMORY.md
```

## 项目二：Field-Consistent Seismic Denoiser

路径：

```text
projects/field_consistent_denoiser
```

定位：

```text
Field-consistent seismic denoising / synthetic-to-field domain-gap experiment system.
```

核心内容：

- synthetic-field domain gap profiling
- amplitude / spectrum / f-k / dip / coherence / phase 多维统计
- field noise bank
- Marmousi + F3 field-noise 受控实验
- Restormer baseline
- prior-injection candidates
- 实验审计与负结果记录

主要文档：

```text
projects/field_consistent_denoiser/README.md
projects/field_consistent_denoiser/EXPERIMENT_PLAN_AUDITED.md
projects/field_consistent_denoiser/lab.md
```

## 项目三：早期自监督地震去噪复现与 Swin/F-K 探索

路径：

```text
projects/seismic_denoise_legacy
```

定位：

```text
Cheng-style self-supervised seismic denoising reproduction and early Swin / F-K exploration.
```

核心内容：

- Cheng et al. 风格 Noisier2Noise + IDR 复现
- CNN U-Net baseline
- Swin U-Net 尝试
- anisotropic window 设计
- F-K loss / teacher 的早期探索
- synthetic ground-roll 数据构建脚本
- 传统 baseline 对比

主要文档：

```text
projects/seismic_denoise_legacy/README.md
projects/seismic_denoise_legacy/项目总结_致导师.md
projects/seismic_denoise_legacy/breakthrough/research_note_domain_gap.md
projects/seismic_denoise_legacy/breakthrough/research_note_natural_solution.md
```

## 说明

这些项目的共同目标不是简单堆叠深度学习模块，而是围绕地震数据的物理和信号特征设计实验：

```text
面波通常低频、低视速度、横向相干；
深层弱反射也可能低频、弱能量、连续性差；
因此地震去噪不能只追求视觉变干净，
还需要检查相位、结构连续性、f-k 能量和 residual 是否偷走有效反射。
```

数据和模型权重未放入仓库。运行实验前需要根据各项目 README 下载或准备数据。

