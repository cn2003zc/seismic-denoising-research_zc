"""
================================================================================
 第二阶段 —— 自监督数据流水线：Noisier2Noise Dataset
================================================================================

 核心原理（对应论文公式 (3)）：
   自监督去噪的关键在于：训练时网络永远看不到干净的原始信号 x，
   只看到不同噪声水平的含噪数据。

 三阶段噪声模型：
   ┌───────────┐     加基础噪声 e₁        ┌───────────┐
   │ 干净信号 x │ ──────────────────────> │ 含噪信号 y │  (模拟真实观测数据)
   │ Clean     │  y = x + 0.01·e₁·σ(x)·n │ Noisy     │
   └───────────┘                          └─────┬─────┘
                                                │ 再加第二轮噪声 e₂
                                                │ noisier = y + 0.01·e₂·σ(x)·n'
                                                ▼
                                          ┌───────────┐
                                          │ 更噪信号 ŷ │  (网络输入)
                                          │ Noisier   │
                                          └─────┬─────┘
                                                │ 网络预测目标: y（注意是 y，不是 x）
                                                ▼
                                          ┌───────────┐
                                          │ 网络输出 ÿ │ ── MSE Loss(y, ÿ)
                                          └───────────┘

 训练时：
   - 输入：noisier (ŷ)  —— 加了两次噪声的"更脏"版本
   - 标签：noisy   (y)  —— 只加了一次噪声的"较干净"版本
   - 网络学会从 ŷ 恢复 y，即学会去除 e₂ 级别的噪声

 推理时（为什么能直接去噪）：
   - 输入：noisy (y) —— 真实观测到的含噪数据
   - 网络将 y 映射到比 y 更干净的方向（趋向 x）
   - 理论依据：当 n 和 n' 是独立零均值噪声时，
     E[y | ŷ] 在足够容量下收敛到一个接近 x 的去噪结果

 噪声参数：
   - e ∈ [5, 40]：参考论文设定的噪声强度范围
   - 0.01 系数：将 e 缩放到合理的噪声量级
   - σ(x) 归一化：噪声幅值与信号的标准差成比例，模拟物理噪声
================================================================================
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SeismicDenoiseDataset(Dataset):
    """
    地震数据自监督去噪 Dataset 类

    实现了 Noisier2Noise (N2N 变体) 自监督策略：
    - 在 __init__ 中为所有干净信号注入第一轮基础噪声 → 生成 y (noisy)
    - 在 __getitem__ 中动态注入第二轮附加噪声 → 生成 ŷ (noisier)
    - 网络学习 ŷ → y 的映射，无需访问 x

    参数:
        clean_patches_path : str
            create_dataset.py 输出的 .npy 文件路径，包含所有干净 patch
            形状: (N, 256, 256), dtype: float32
        mode : str, 可选 'train' 或 'test'
            'train': 返回 (noisier, noisy, clean) 三元组
                     clean 仅用于外部监控指标（如 SNR），不参与梯度更新
            'test':  返回 (noisy, clean) 二元组，用于最终定量评估
        seed : int
            随机种子，固定后可复现相同的基础噪声注入结果，
            保证每次实验的"观测含噪数据 y"完全一致
    """

    def __init__(self, clean_patches_path, mode='train', seed=42):
        super().__init__()
        self.mode = mode

        # --- 1. 加载干净地震信号 x ---
        # 形状: (2880, 256, 256), dtype 统一为 float32 以匹配 PyTorch 默认精度
        self.clean_data = np.load(clean_patches_path).astype(np.float32)

        # --- 2. 固定噪声注入的随机状态 ---
        # 目的：确保每次实例化 Dataset 时，同一个 idx 对应的基础噪声完全一致
        # 这是科学实验的基本要求——可复现性
        np.random.seed(seed)

        # --- 3. 为每个 patch 生成独立的噪声强度 e₁ ---
        # 噪声强度在 [5, 40] 之间均匀随机分布：
        #   - 下限 5：保证有足够噪声让网络去学
        #   - 上限 40：模拟高噪声场景
        #   - 均匀分布：让网络见过各种噪声水平，推理时才能泛化
        self.noise_levels = np.random.uniform(5, 40, size=len(self.clean_data))

        # --- 4. 逐 patch 注入第一轮基础噪声，生成 y (noisy) ---
        # 按论文公式 (3): y = x + 0.01 * e * σ(x) * randn(size(x))
        #   - 0.01: 缩放系数，把 e 从百分比映射为实际噪声幅度
        #   - σ(x): x 的标准差，确保噪声量级与信号振幅匹配
        #   - randn: 标准正态分布随机噪声（均值为 0，方差为 1）
        print(f"正在初始化 [{mode}] 数据集，模拟注入论文公式(3)基础随机噪声...")

        self.noisy_data = np.zeros_like(self.clean_data)
        for i in range(len(self.clean_data)):
            x = self.clean_data[i]              # 干净信号
            e = self.noise_levels[i]            # 噪声强度参数
            std_x = np.std(x)                   # 信号标准差 (标量)

            # 论文公式(3)：物理驱动的噪声注入
            noise = 0.01 * e * std_x * np.random.randn(*x.shape)
            self.noisy_data[i] = x + noise

        print(f"-> 含噪数据集初始化成功！总样本数: {len(self.clean_data)}")

    def __len__(self):
        """返回数据集总样本数"""
        return len(self.clean_data)

    def __getitem__(self, idx):
        """
        按索引获取训练/测试样本

        返回规则（按 mode）：
          mode='train' → (noisier_tensor, noisy_tensor, clean_tensor)
            - noisier_tensor: 网络输入（加了两次噪声）
            - noisy_tensor:   训练标签（只加了一次噪声）
            - clean_tensor:   仅用于外部的 SNR/SSIM 监控计算，
                              绝对不能传入 optimizer 参与梯度更新！
                              这是自监督的核心约束。

          mode='test' → (noisy_tensor, clean_tensor)
            - noisy_tensor:  网络输入（含噪观测数据）
            - clean_tensor:  评估对比用的金标准

        Tensor 形状：(1, 256, 256) — (Channel, Height, Width)
          Channel=1 表示单通道灰度地震图像
        """
        x = self.clean_data[idx]    # 干净信号 (256, 256)
        y = self.noisy_data[idx]    # 含噪信号 (256, 256) — 仅加了一次噪声

        # 转为 PyTorch Tensor，并扩展通道维度
        # unsqueeze(0): (256, 256) → (1, 256, 256)
        x_tensor = torch.from_numpy(x).unsqueeze(0).float()
        y_tensor = torch.from_numpy(y).unsqueeze(0).float()

        if self.mode == 'train':
            # ================================================================
            # 训练模式：动态注入第二轮噪声 → Noisier2Noise 策略
            # ================================================================
            #
            # 为什么不在 __init__ 中预生成 noisier，而是在每次 __getitem__
            # 中动态生成？
            #   答：因为每个 epoch 的 noise 都不同，相当于无限数据增强！
            #      网络在每个 epoch 看到的 ŷ 都不一样（虽然底层 y 和 x 不变），
            #      这极大增加了训练数据的多样性，防止过拟合。
            #
            # 噪声参数 e₂ 同样在 [5, 40] 随机采样：
            e_add = np.random.uniform(5, 40)

            # 噪声幅值仍然与 σ(x) 成比例（不是 σ(y)！）
            # 原因：我们要保证附加噪声的量级与干净信号的可变性一致
            std_x = np.std(x)

            # 在 y 的基础上再加噪声 → ŷ (noisier)
            # 注意：这里对 y（形状 (256, 256)）加噪，生成等形状的 noisier
            noise_add = 0.01 * e_add * std_x * np.random.randn(*y.shape)
            noisier = y + noise_add

            noisier_tensor = torch.from_numpy(noisier).unsqueeze(0).float()

            # 返回三元组：
            #   [0] noisier → 喂给网络
            #   [1] noisy   → 计算 Loss 的目标
            #   [2] clean   → 仅用于外部监控 (在 train.py 的验证阶段计算 SNR)
            return noisier_tensor, y_tensor, x_tensor

        else:
            # ================================================================
            # 测试模式：直接返回含噪输入 + 干净标签
            # ================================================================
            # 推理时不需要 noisier，因为真实场景下我们只有一次含噪观测 y
            return y_tensor, x_tensor


# ============================================================================
# 快速验证：直接运行此文件测试数据流是否通畅
# ============================================================================
if __name__ == '__main__':
    npy_path = 'marmousi_clean_patches.npy'

    # 创建训练数据集实例
    train_dataset = SeismicDenoiseDataset(npy_path, mode='train')

    # 放入 PyTorch DataLoader
    #   batch_size=16: 每次取 16 个样本并行处理
    #   shuffle=True:  每个 epoch 打乱顺序，破坏相邻 patch 间的空间相关性
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    # 取出一个 Batch 检查形状
    noisier_batch, y_batch, x_batch = next(iter(train_loader))

    print("\n[数据流测试结果]:")
    print(f"  网络输入 (Noisier) 形状: {noisier_batch.shape}  期望: (16, 1, 256, 256)")
    print(f"  训练标签 (Noisy y) 形状: {y_batch.shape}       期望: (16, 1, 256, 256)")
    print(f"  监控参考 (Clean x) 形状: {x_batch.shape}       期望: (16, 1, 256, 256)")

    # 验证形状一致性
    assert noisier_batch.shape == (16, 1, 256, 256), "Noisier 形状错误！"
    assert y_batch.shape      == (16, 1, 256, 256), "Noisy 形状错误！"
    assert x_batch.shape      == (16, 1, 256, 256), "Clean 形状错误！"

    # 验证数据范围（地震振幅通常在 ±1 量级）
    print(f"  干净数据范围: [{x_batch.min():.3f}, {x_batch.max():.3f}]")
    print(f"  含噪数据范围: [{y_batch.min():.3f}, {y_batch.max():.3f}]")
    print(f"  更噪数据范围: [{noisier_batch.min():.3f}, {noisier_batch.max():.3f}]")
    print("🎉 PyTorch 数据流水线完全通畅！")
