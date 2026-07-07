# 自监督地震数据去噪

复现 Cheng et al. (2024) Geophysics 自监督方法, 在此基础上探索 Swin Transformer + 各向异性窗口 + F-K 物理约束

## 项目结构

```
seismic_denoise/
├── train_shot_split.py      自监督训练 (Noisier2Noise 预热 + IDR, 炮级分割)
├── train_supervised.py      有监督训练 (对比基线)
├── model.py                 CNN U-Net (Cheng 2024 Figure 4 复现)
├── dataset.py               Noisier2Noise Dataset
├── metrics.py               SNR / PSNR / SSIM
├── create_dataset.py        .mat -> 滑动窗口 -> .npy
├── evaluate.py              patch 级评估 (炮级测试集)
├── eval_fig7.py             多噪声水平 SNR/MAE 曲线
├── denoise_shot.py          全炮滑动窗口推理
├── marmousi_clean_patches.npy  训练数据 (2880 patches, 256x256)
│
├── breakthrough/            改进探索
│   ├── swin_unet.py         Progressive Anisotropic Swin U-Net
│   ├── train_swin.py        Swin vs CNN 对比实验
│   ├── fk_loss.py           F-K 域地滚波约束 (软约束, 非硬 mask)
│   ├── augment.py           地震数据增强 (余弦 taper 安全增强)
│   └── make_groundroll.py   合成地滚波数据集生成
│
└── improvements/
    └── physics_loss.py      6 种物理约束损失 (备用, 仅 fk_domain 在初步实验中有效)
```

## 方法路线

```
Cheng 2024 复现 -> Swin Transformer 骨架 -> 各向异性窗口 (16x4) -> F-K 约束 -> 地滚波压制
```

| 步骤 | 内容 | 状态 |
|:---|:---|:---:|
| Baseline | Cheng 2024 复现 (Noisier2Noise + IDR, 14 炮) | 代码完成, 已初步验证 |
| Step 1 | Swin U-Net 骨架 (全局感受野) | 代码完成, 已初步验证 |
| Step 2 | Progressive Anisotropic Window (16x4, Stage 3-5) | 代码完成, 待 GPU |
| Step 3 | F-K Domain 地滚波约束 | 代码完成, 待 GPU |
| Step 4 | 合成地滚波数据集 | 代码完成, 待 GPU |

## 本文贡献 (相对 Cheng 2024)

1. **Progressive Anisotropic Window**: Swin 注意力窗口从正方形 (8x8) 改为阶段自适应矩形 (16x4, 8x4 等), 横向拉长匹配同相轴连续性, 零额外参数
2. **F-K Domain Physics Constraint**: 在 f-k 域地滚波区域施加能量惩罚项 (log-magnitude weighting, 非硬滤波), 通过 loss 梯度引导网络学习压制, 不依赖干净标签, 完全自监督
3. **Coherent noise 验证**: 在 Marmousi 合成面波数据集上系统验证框架对相干噪声的压制能力

Cheng 2024 的设计 (raw input skip, 5 层 U-Net, Noisier2Noise+IDR) 在 model.py 和 train_shot_split.py 中原样复现, 作为基线。

## 快速开始

```bash
# 1. 生成地滚波数据集
cd breakthrough && python make_groundroll.py

# 2. 4 组消融实验 (一次跑完, 自动输出贡献分解)
python train_swin.py

# 3. 自监督基线
cd .. && python train_shot_split.py

# 5. 评估
python eval_fig7.py -m <model_path>
python denoise_shot.py -m <model_path> -s 1
```

## Progressive Anisotropic Window 配置

```
Stage 1 (256x256): 8x8    正方形, 学局部纹理
Stage 2 (128x128): 8x8    正方形
Stage 3 (64x64):   16x4   各向异性, 横向拉长
Stage 4 (32x32):   16x4   各向异性
Stage 5 (16x16):   8x4    各向异性
Bottleneck (8x8):  4x4    正方形
```

## 初步结果 (服务器, 待 GPU 复核)

| 实验 | 结果 | 备注 |
|:---|:---|:---|
| CNN 自监督 (14炮) | Test SNR +2.40 dB, SSIM 0.960 | Cheng 2024 复现 |
| Swin 8x8 (14炮, batch=8) | Test SNR +3.22 dB, SSIM 0.965 | batch=8, ch=32-160 |
| CNN 有监督上界 | Test SNR +5.05 dB, SSIM 0.945 | 有监督对比 |
| IDR 峰值 | +4.15 dB | 自监督迭代精炼 |
| Swin 代码审计 | 通过 | 前向/梯度/注意力掩码/RPB 全验证 |

## 参考文献

- Cheng et al. (2024). *Geophysics*, 89(6), V591-V603.
- Liu et al. (2021). Swin Transformer. *ICCV*.
