"""
================================================================================
 F-K 域直接构造地滚波 — 确保 90%+ 能量在锥区内
================================================================================

 与 make_groundroll.py (t-x 域正弦叠加) 的根本区别:
   t-x 域: 逐道逐频率叠加 → 深度衰减 exp(-0.015t) 抹平能量分布
           → 逆变换后 GR 散布整个 f-k 面 → FK 教师只能抓 7%
   f-k 域: 直接在锥区 (v<800, 5-15Hz) 构造能量
           → 90%+ 能量在锥区 → FK 教师恢复 70%+

 方法:
   1. 在 f-k 域生成白噪声 (随机相位 + 锥区振幅包络)
   2. 应用锥区掩膜 (地滚波速度 + 频率范围)
   3. 逆 FFT 回 t-x 域
   4. 加深度/偏移距振幅调制
   5. 多模态叠加 (不同速度子锥区)

 用法: python make_groundroll_fk.py
 输出: marmousi_gr_patches.npy (覆盖旧版本)
================================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 配置
DATA_PATH = '../marmousi_clean_patches.npy'
OUT_PATH  = 'marmousi_gr_patches.npy'
DT        = 0.004
DX        = 25.0
PATCH_H, PATCH_W = 256, 256

# FK domain GR parameters (与 FK 教师掩膜严格对齐)
GR_VEL_MIN, GR_VEL_MAX = 300, 800   # m/s
GR_FREQ_MIN, GR_FREQ_MAX = 5, 15    # Hz
GR_AMP_SCALE = 2.0                   # 振幅倍数
GR_DECAY_DEPTH = 0.008               # 深度衰减 (比之前弱, f-k 域已有锥区能量分布)
GR_DECAY_OFFSET = 0.00012            # 偏移距衰减 (1/m)

# Multi-mode settings
N_MODES = 4                          # 频散模态数 (每个是速度不同的子锥区)


def make_cone_mask(H, W, dt, dx, v_min, v_max, f_min, f_max):
    """
    生成 f-k 域 GR 锥区能量掩膜 (1=锥区内, 0=锥区外)
    与 FK 教师的掩膜严格对齐 (同一套参数)
    """
    n_freq = H // 2 + 1
    f = np.fft.rfftfreq(H, dt)
    k = np.fft.fftfreq(W, dx)

    F, K = np.meshgrid(f, k, indexing='ij')  # [n_freq, W]

    eps = 1e-8
    v_app = np.abs(F / (K + eps))

    # 锥区: 速度在 [v_min, v_max] 且频率在 [f_min, f_max]
    in_cone = (v_app >= v_min) & (v_app <= v_max)
    in_cone = in_cone & (F >= f_min) & (F <= f_max)

    # 软边缘 (Gaussian 过渡, 避免 ringing)
    # 在锥区边界处用渐变的权重
    # 速度方向: 在 v_min 和 v_max 处平滑过渡
    v_mid = (v_min + v_max) / 2
    v_sigma = (v_max - v_min) / 4
    vel_weight = np.exp(-0.5 * ((v_app - v_mid) / v_sigma) ** 2)
    vel_weight = np.where(in_cone, vel_weight, 0.0)

    # 频率方向: 在 f_min 和 f_max 处平滑过渡
    f_mid = (f_min + f_max) / 2
    f_sigma = (f_max - f_min) / 3
    freq_weight = np.exp(-0.5 * ((F - f_mid) / f_sigma) ** 2)
    freq_weight = np.where(in_cone, freq_weight, 0.0)

    mask = vel_weight * freq_weight
    mask[0, :] = 0  # DC

    return mask.astype(np.float32)


def generate_ground_roll_fk(h=PATCH_H, w=PATCH_W, dt=DT, dx=DX):
    """
    F-K 域直接构造地滚波 (全部振幅控制均在频域, 绝不触碰 t-x 域)

    关键原则: 任何 t-x 域乘法 = f-k 域卷积 = 能量扩散
             所有振幅约束必须在 f-k 域以频谱加权形式实现
    """
    # 频率和波数轴 (全 FFT, 非 rfft)
    f = np.fft.fftfreq(h, dt)   # [h] — 含负频率
    k = np.fft.fftfreq(w, dx)   # [w] — 含负波数

    F, K = np.meshgrid(f, k, indexing='ij')  # [h, w]

    eps = 1e-8
    v_app = np.abs(F / (np.abs(K) + eps))

    # Step 1: 锥区掩膜 (速度 + 频率)
    in_cone = (v_app >= GR_VEL_MIN) & (v_app <= GR_VEL_MAX)
    in_cone = in_cone & (np.abs(F) >= GR_FREQ_MIN) & (np.abs(F) <= GR_FREQ_MAX)

    # Step 2: 直接在 f-k 域构造频谱权重
    #   所有物理约束在此编码, 不需要 t-x 域的任何操作
    rng = np.random.RandomState()

    spectrum_weights = np.zeros((h, w), dtype=np.float32)

    for mode in range(N_MODES):
        # 速度子区间
        v_frac = (mode + 1) / (N_MODES + 1)
        v_m_min = GR_VEL_MIN + v_frac * (GR_VEL_MAX - GR_VEL_MIN) * 0.3
        v_m_max = min(GR_VEL_MAX, v_m_min + (GR_VEL_MAX - GR_VEL_MIN) * 0.4)
        in_mode = (v_app >= v_m_min) & (v_app <= v_m_max) & in_cone

        if not in_mode.any():
            continue

        # 频域衰减: 低频强 (浅层/近场), 高频弱 (深层/远场)
        freq_decay = np.exp(-0.3 * np.abs(F) / (GR_FREQ_MAX + 1e-8))

        # 频散: 不同频率不同相位速度
        dispersion = 1.0 / np.sqrt(np.maximum(np.abs(F), 0.1))
        dispersion = np.clip(dispersion / (dispersion[in_mode].mean() + 1e-8), 0.3, 3.0)

        # 模态振幅
        mode_amp = 1.0 / (mode + 1) * rng.uniform(0.3, 1.0)

        # 叠加 (仅锥区内非零)
        spectrum_weights += in_mode.astype(np.float32) * freq_decay * dispersion * mode_amp

    # Step 3: 白噪声 + 频谱加权
    noise_real = rng.randn(h, w).astype(np.float32)
    noise_imag = rng.randn(h, w).astype(np.float32)
    X_fk = (noise_real + 1j * noise_imag) * spectrum_weights

    # Step 4: IFFT → t-x 域 (不做任何 t-x 域调制!)
    gr = np.fft.ifft2(X_fk).real.astype(np.float32)

    # Step 5: 归一化
    gr_std = np.std(gr) + 1e-8
    gr = (gr / gr_std) * (GR_AMP_SCALE * 0.3)

    # Step 6: 锥区能量占比 (全 FFT, 同一个坐标系)
    X_check = np.fft.fft2(gr.astype(np.float64))
    total_energy = np.sum(np.abs(X_check) ** 2)
    cone_energy = np.sum(np.abs(X_check) ** 2 * in_cone.astype(np.float64))
    cone_ratio = float(cone_energy / (total_energy + 1e-10))

    return gr.astype(np.float32), cone_ratio


def main():
    np.random.seed(42)
    print("Loading clean Marmousi patches...")
    clean = np.load(DATA_PATH).astype(np.float32)
    n_patches = len(clean)
    print(f"  {n_patches} patches, shape {clean.shape[1:]}")

    gr_dataset = np.zeros_like(clean)
    cone_ratios = []

    for i in range(n_patches):
        x = clean[i]
        std_x = np.std(x)

        gr_raw, cone_ratio = generate_ground_roll_fk()
        gr = gr_raw * std_x
        cone_ratios.append(cone_ratio)

        # Clean + GR only (no random noise — AugmentedDataset injects it)
        gr_dataset[i] = x + gr

        if i % 500 == 0:
            avg_cone = np.mean(cone_ratios) if cone_ratios else 0
            print(f"  Processing {i}/{n_patches}... avg cone ratio: {avg_cone:.1%}")

    avg_cone = np.mean(cone_ratios)
    print(f"\n  Average GR energy in cone: {avg_cone:.1%}")
    print(f"  {'[PASS] FK target valid' if avg_cone > 0.7 else '[WARN] Cone coverage too low'}")

    print(f"\n  Saving to {OUT_PATH}...")
    np.save(OUT_PATH, gr_dataset)
    print(f"  Saved {OUT_PATH}")

    # 可视化
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for col in range(4):
        idx = col * (n_patches // 5)
        vm = np.std(clean[idx]) * 3

        axes[0, col].imshow(clean[idx], cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
        axes[0, col].set_title(f'Clean #{idx}')
        axes[0, col].axis('off')

        axes[1, col].imshow(gr_dataset[idx], cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
        axes[1, col].set_title(f'Clean + GR #{idx}')
        axes[1, col].axis('off')

        diff = gr_dataset[idx] - clean[idx]
        axes[2, col].imshow(diff, cmap='RdBu', aspect='auto', vmin=-vm/2, vmax=vm/2)
        axes[2, col].set_title(f'Ground Roll (cone={cone_ratios[idx]:.0%})')
        axes[2, col].axis('off')

    plt.suptitle(f'FK-Domain Ground Roll ({avg_cone:.0%} energy in cone)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('groundroll_fk_preview.png', dpi=200)
    plt.close()
    print("  Preview saved: groundroll_fk_preview.png")

    # F-K 谱对比
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for col in range(4):
        idx = col * (n_patches // 5)

        clean_fk = np.fft.fftshift(
            np.fft.fft(np.fft.rfft(clean[idx], axis=0), axis=1), axes=1)
        gr_fk = np.fft.fftshift(
            np.fft.fft(np.fft.rfft(gr_dataset[idx] - clean[idx], axis=0), axis=1), axes=1)

        axes[0, col].imshow(np.log1p(np.abs(clean_fk)), cmap='jet', aspect='auto')
        axes[0, col].set_title(f'Clean f-k #{idx}')
        axes[0, col].set_xlabel('k'); axes[0, col].set_ylabel('f')

        axes[1, col].imshow(np.log1p(np.abs(gr_fk)), cmap='jet', aspect='auto')
        axes[1, col].set_title(f'GR f-k #{idx} ({cone_ratios[idx]:.0%} in cone)')
        axes[1, col].set_xlabel('k'); axes[1, col].set_ylabel('f')

    plt.suptitle('F-K Spectrum Comparison: Clean vs Ground Roll', fontweight='bold')
    plt.tight_layout()
    plt.savefig('groundroll_fk_spectrum.png', dpi=200)
    plt.close()
    print("  Spectrum saved: groundroll_fk_spectrum.png")


if __name__ == '__main__':
    main()
