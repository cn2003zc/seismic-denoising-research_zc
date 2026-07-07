"""
================================================================================
 地震数据安全增强 — 不破坏物理意义的数据扩充
================================================================================

 对地震道集有效的增强:
   1. 时间平移 (随机 ±shift 采样点)
   2. 随机遮道 (mask 掉部分接收道 → 模拟坏道)
   3. 振幅缩放 (随机 ×gain)
   4. 道间随机时移微扰 (模拟剩余静校正误差)

 不能用在地震上的 CV 增强:
   ✗ 水平翻转 → 接收道排列是单向的
   ✗ 旋转/剪切  → 时间轴和空间轴物理意义不同
   ✗ 颜色抖动   → 振幅有物理含义

 用法:
   from augment import seismic_augment
   noisy, clean = seismic_augment(noisy, clean, p=0.5)
================================================================================
"""

import numpy as np


def seismic_augment(noisy: np.ndarray, clean: np.ndarray = None,
                    p: float = 0.5,
                    max_time_shift: int = 20,
                    mask_trace_prob: float = 0.1,
                    amp_range: tuple = (0.8, 1.2),
                    jitter_std: float = 0.0) -> tuple:
    """
    地震数据安全增强

    参数:
        noisy, clean: (H, W) 或 (B, H, W) 的含噪/干净数据
        p: 每种增强的触发概率
        max_time_shift: 最大时间平移 (±采样点)
        mask_trace_prob: 随机遮道的概率
        amp_range: 振幅缩放范围 (min, max)
        jitter_std: 道间微时移的标准差 (采样点)

    返回:
        augmented_noisy, augmented_clean (clean 为 None 时只返回 noisy)
    """
    is_batch = noisy.ndim == 3
    if not is_batch:
        noisy = noisy[np.newaxis]
        if clean is not None:
            clean = clean[np.newaxis]

    B, H, W = noisy.shape
    aug_noisy = noisy.copy()
    aug_clean = clean.copy() if clean is not None else None

    for b in range(B):
        # ---- 1. 时间平移 (带余弦 taper 避免硬截断高频伪影) ----
        if np.random.random() < p:
            shift = np.random.randint(-max_time_shift, max_time_shift + 1)
            taper_len = min(6, abs(shift)) if shift != 0 else 0
            if shift > 0:
                aug_noisy[b, shift:] = noisy[b, :-shift]
                aug_noisy[b, :shift] = 0
                if taper_len > 0 and shift > taper_len:
                    taper = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, taper_len))
                    aug_noisy[b, shift:shift+taper_len] *= taper.reshape(-1, 1)
                if aug_clean is not None:
                    aug_clean[b, shift:] = clean[b, :-shift]
                    aug_clean[b, :shift] = 0
            elif shift < 0:
                shift_abs = -shift
                aug_noisy[b, :-shift_abs] = noisy[b, shift_abs:]
                aug_noisy[b, -shift_abs:] = 0
                if taper_len > 0 and shift_abs > taper_len:
                    taper = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, taper_len))
                    aug_noisy[b, -shift_abs:-shift_abs+taper_len] *= taper.reshape(-1, 1)
                if aug_clean is not None:
                    aug_clean[b, :-shift_abs] = clean[b, shift_abs:]
                    aug_clean[b, -shift_abs:] = 0

        # ---- 2. 随机遮道 (模拟坏道 → 强制学习空间插值) ----
        if np.random.random() < p and mask_trace_prob > 0:
            mask = np.random.random(W) > mask_trace_prob
            aug_noisy[b, :, ~mask] = 0.0
            if aug_clean is not None:
                aug_clean[b, :, ~mask] = 0.0

        # ---- 3. 振幅缩放 ----
        if np.random.random() < p:
            gain = np.random.uniform(*amp_range)
            aug_noisy[b] *= gain
            if aug_clean is not None:
                aug_clean[b] *= gain

        # ---- 4. 道间微时移 (可选, 默认关闭) ----
        if jitter_std > 0 and np.random.random() < p:
            for w in range(W):
                shift = int(np.random.randn() * jitter_std)
                if shift != 0:
                    trace = aug_noisy[b, :, w].copy()
                    aug_noisy[b, :, w] = np.roll(trace, shift)
                    if shift > 0:
                        aug_noisy[b, :shift, w] = 0
                    else:
                        aug_noisy[b, shift:, w] = 0

    if not is_batch:
        aug_noisy = aug_noisy[0]
        if aug_clean is not None:
            aug_clean = aug_clean[0]

    if aug_clean is not None:
        return aug_noisy, aug_clean
    return aug_noisy


# ============================================================================
# 快速验证
# ============================================================================

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # 生成模拟道集
    H, W = 256, 128
    t = np.linspace(0, 4 * np.pi, H).reshape(-1, 1)
    x = np.linspace(0, 2 * np.pi, W).reshape(1, -1)
    clean = 0.5 * np.sin(t + 0.3 * x) + 0.3 * np.sin(2 * t - 0.2 * x)
    noisy = clean + 0.1 * np.random.randn(H, W)

    # 增强
    aug_noisy, aug_clean = seismic_augment(noisy, clean, p=1.0,
                                           max_time_shift=20,
                                           mask_trace_prob=0.1,
                                           amp_range=(0.8, 1.2))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, arr, title in [
        (axes[0, 0], clean, 'Original Clean'),
        (axes[0, 1], noisy, 'Original Noisy'),
        (axes[1, 0], aug_noisy, 'Augmented Noisy'),
        (axes[1, 1], aug_noisy - noisy, 'Difference'),
    ]:
        vm = np.std(arr) * 3
        ax.imshow(arr, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
        ax.set_title(title)
        ax.axis('off')

    plt.suptitle('Seismic Data Augmentation', fontweight='bold')
    plt.tight_layout()
    plt.savefig('augment_demo.png', dpi=150)
    plt.close()
    print('[Save] augment_demo.png')
    print('Done — augmentation module ready.')
