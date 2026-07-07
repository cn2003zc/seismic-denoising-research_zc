"""
================================================================================
 合成地滚波数据集生成器
 在干净 Marmousi 数据上叠加物理逼真的地滚波 + 随机噪声

 地滚波特征 (符合陆上地震采集物理):
   - 低频主频 (5-15 Hz)
   - 低视速度 (200-800 m/s, 陡倾角分布)
   - 频散: 低频慢/高频快 (相速度随频率变化)
   - 振幅随深度/偏移距指数衰减
   - 扇形能量分布 (近偏移距强, 远偏移距弱)

 用法: python make_groundroll.py
 输出: marmousi_gr_patches.npy (含地滚波 + 随机噪声的数据集)
       marmousi_clean_patches.npy 保持不变 (干净标签)
================================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 配置
DATA_PATH = '../marmousi_clean_patches.npy'
OUT_PATH  = 'marmousi_gr_patches.npy'
DT        = 0.004      # 时间采样间隔 (s)
DX        = 25.0       # 道间距 (m)
PATCH_H   = 256        # patch 高度 (时间采样点)
PATCH_W   = 256        # patch 宽度 (道数)
NOISE_E   = 15         # 随机噪声强度

# 地滚波参数
GR_VEL_MIN   = 300      # 最小相速度 (m/s) — 低频端
GR_VEL_MAX   = 800      # 最大相速度 (m/s) — 高频端
GR_FREQ_MIN  = 5        # 最低频率 (Hz)
GR_FREQ_MAX  = 15       # 最高频率 (Hz)
GR_AMP_SCALE = 2.5      # 地滚波振幅倍数 (相对信号 std)
GR_DECAY     = 0.015    # 深度衰减系数
GR_ANGLE_MIN = 35       # 地滚波锥最小倾角 (度, 相对水平)
GR_ANGLE_MAX = 75       # 地滚波锥最大倾角 (度)


def generate_ground_roll_patch(h=PATCH_H, w=PATCH_W, dt=DT, dx=DX):
    """
    为单个 256×256 patch 合成地滚波

    原理:
      1. 在 f-k 域生成扇形地滚波能量
      2. 用多个频散模态叠加 (模拟面波频散)
      3. 振幅随时间和偏移距衰减
      4. 加随机相位使每次生成的波场不同

    返回: (h, w) 的地滚波噪声
    """
    gr = np.zeros((h, w), dtype=np.float32)

    # 频率轴
    freqs = np.fft.rfftfreq(h, dt)
    n_freq = len(freqs)
    # 波数轴
    ks = np.fft.fftfreq(w, dx)

    # 频散: 频率相关的相速度
    # 低频 → GR_VEL_MIN, 高频 → GR_VEL_MAX
    f_norm = np.clip((freqs - GR_FREQ_MIN) / (GR_FREQ_MAX - GR_FREQ_MIN + 1e-8), 0, 1)
    v_phase = GR_VEL_MIN + f_norm * (GR_VEL_MAX - GR_VEL_MIN)

    # 为每个频率分量生成对应波数的地滚波
    n_modes = np.random.randint(3, 7)  # 3-6 个频散模态
    for mode in range(n_modes):
        # 模态速度微调
        v_mode = v_phase * (0.8 + 0.4 * np.random.random())

        # 时间-空间域构造: 线性同相轴 + 频散
        for i in range(w):
            # 偏移距
            offset = i * dx
            # 到达时: 偏移距 / 视速度
            t_arrival = offset / (v_mode[n_freq // 2] + 1e-8)

            # 每个频率分量
            for j in range(1, n_freq):
                f = freqs[j]
                if f < 1e-6:
                    continue

                # 频散相速度
                v = v_mode[j]
                # 波数
                k = f / (v + 1e-8)
                # 相位
                phase = 2 * np.pi * (f * np.arange(h) * dt + k * offset)
                # 振幅: 频率加权 + 随机相位
                amp = np.exp(-GR_DECAY * np.arange(h))  # 深度衰减
                amp *= np.exp(-abs(offset) / 3000)       # 偏移距衰减
                amp /= (1 + abs(f - 10) / 5)             # 频率窗
                amp *= (0.5 + 0.5 * np.random.random())

                gr[:, i] += amp * np.sin(phase + np.random.random() * 2 * np.pi) / n_freq

        # 模态振幅缩放
        gr *= 0.3 / (mode + 1)

    # 归一化到合理范围
    gr /= (np.std(gr) + 1e-8)
    gr *= GR_AMP_SCALE * 0.3

    # 不规则振幅扰动: 模拟检波器耦合差异和野外振幅不规则性
    # 避免合成地滚波过于"干净"导致野外数据上失效
    gr *= (1.0 + 0.3 * np.random.randn(*gr.shape))

    return gr.astype(np.float32)


def main():
    np.random.seed(42)  # 固定随机种子, 确保 GR 数据可复现
    print("Loading clean Marmousi patches...")
    clean = np.load(DATA_PATH).astype(np.float32)
    n_patches = len(clean)
    print(f"  {n_patches} patches, shape {clean.shape[1:]}")

    gr_dataset = np.zeros_like(clean)
    clean_for_ref = clean.copy()

    for i in range(n_patches):
        x = clean[i]
        std_x = np.std(x)

        # 1. 地滚波
        gr = generate_ground_roll_patch() * std_x

        # 2. 叠加: 干净数据 + 地滚波 (不加重噪)
        # 随机噪声由 AugmentedDataset 统注入
        # 确保 target 和 input 享同一个 noise base (N2N 前提)
        gr_dataset[i] = x + gr

        if i % 500 == 0:
            print(f"  Processing {i}/{n_patches}...")

    print(f"  Done. Saving to {OUT_PATH}...")
    np.save(OUT_PATH, gr_dataset)
    print(f"  Saved {OUT_PATH}")

    # 可视化前 4 个 sample
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for col in range(4):
        idx = col * (n_patches // 5)
        vm = np.std(clean_for_ref[idx]) * 3

        axes[0, col].imshow(clean_for_ref[idx], cmap='gray', aspect='auto',
                            vmin=-vm, vmax=vm)
        axes[0, col].set_title(f'Clean #{idx}')
        axes[0, col].axis('off')

        axes[1, col].imshow(gr_dataset[idx], cmap='gray', aspect='auto',
                            vmin=-vm, vmax=vm)
        axes[1, col].set_title(f'Clean + GR + Noise #{idx}')
        axes[1, col].axis('off')

        diff = gr_dataset[idx] - clean_for_ref[idx]
        axes[2, col].imshow(diff, cmap='RdBu', aspect='auto',
                            vmin=-vm / 2, vmax=vm / 2)
        axes[2, col].set_title(f'Ground Roll + Noise')
        axes[2, col].axis('off')

    plt.suptitle('Synthetic Ground Roll Dataset', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('groundroll_preview.png', dpi=200)
    plt.close()
    print("  Preview saved: groundroll_preview.png")


if __name__ == '__main__':
    main()
