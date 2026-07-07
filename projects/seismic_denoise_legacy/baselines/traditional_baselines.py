"""
================================================================================
 传统地震去噪基线方法 (无需训练, 纯信号处理)

 1. F-K 域滤波: 在 f-k 谱上切除低视速度区域 (地滚波)
 2. 小波阈值去噪: 每道独立做小波分解 + VisuShrink 软阈值 + 重构

 用法:
   from baselines.traditional_baselines import fk_filter, wavelet_denoise
   denoised = fk_filter(noisy_data, dt=0.004, dx=25.0)
   denoised = wavelet_denoise(noisy_data)
================================================================================
"""

import numpy as np


# ============================================================================
# F-K 域滤波
# ============================================================================

def fk_filter(data, dt=0.004, dx=25.0, v_gr_max=1200.0,
              freq_min=2.0, freq_max=20.0):
    """
    F-K 域低视速度切除 (硬滤波)

    在非 shift 域直接用 fftfreq 构造掩码, 避免 shift 域频率对齐错误。

    参数:
        data: (H, W) 含噪地震数据
        dt: 时间采样间隔 (s), dx: 道间距 (m)
        v_gr_max: 地滚波最大视速度 (m/s)
        freq_min, freq_max: 地滚波频率范围 (Hz)

    返回:
        (H, W) 滤波后数据
    """
    H, W = data.shape

    # 2D FFT
    X = np.fft.fft2(data.astype(np.float64))

    # 频率和波数轴 (直接对应非 shift 的 FFT 输出)
    freqs = np.fft.fftfreq(H, dt).reshape(-1, 1)  # (H, 1)
    ks = np.fft.fftfreq(W, dx).reshape(1, -1)      # (1, W)

    # 视速度
    eps = 1e-8
    v_app = np.abs(freqs / (ks + eps))

    # 保留区域: 视速度 > v_gr_max, 或不在面波频率范围
    keep = (v_app > v_gr_max)
    keep = keep | (np.abs(freqs) < freq_min)
    keep = keep | (np.abs(freqs) > freq_max)
    keep[0, 0] = True  # DC 分量始终保留

    X_filtered = X * keep

    return np.real(np.fft.ifft2(X_filtered)).astype(np.float32)


# ============================================================================
# 小波阈值去噪
# ============================================================================

def _wavelet_threshold_trace(trace, wavelet='db8', level=4, mode='soft'):
    """
    单道小波阈值去噪 (VisuShrink: 全局阈值)

    参数:
        trace: (H,) 1D 信号
        wavelet: 小波基 (db8, 地震信号常用)
        level: 分解层数 (256 点用 4 层)
        mode: 'soft' (软阈值, 更平滑) 或 'hard'

    返回:
        (H,) 去噪后信号
    """
    import pywt

    coeffs = pywt.wavedec(trace, wavelet, level=level)

    # VisuShrink 阈值: sigma * sqrt(2 log N)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(trace)))

    # 阈值处理 (保留近似系数)
    coeffs_thresh = [coeffs[0]]
    for c in coeffs[1:]:
        if mode == 'soft':
            c_thresh = np.sign(c) * np.maximum(np.abs(c) - threshold, 0)
        else:
            c_thresh = c * (np.abs(c) >= threshold)
        coeffs_thresh.append(c_thresh)

    # 重构 + 长度保护 (pywt 在某些输入长度下会改变信号长度)
    rec = pywt.waverec(coeffs_thresh, wavelet)
    if len(rec) > len(trace):
        rec = rec[:len(trace)]
    elif len(rec) < len(trace):
        rec = np.pad(rec, (0, len(trace) - len(rec)))
    return rec


def wavelet_denoise(data, wavelet='db8', level=4, mode='soft'):
    """
    小波阈值去噪: 逐道处理

    参数:
        data: (H, W) 含噪地震数据
        wavelet: 小波基 (db8)
        level: 分解层数
        mode: 'soft' (软阈值) 或 'hard'

    返回:
        (H, W) 去噪后数据
    """
    H, W = data.shape
    out = np.zeros_like(data, dtype=np.float32)

    for i in range(W):
        out[:, i] = _wavelet_threshold_trace(
            data[:, i].astype(np.float64),
            wavelet=wavelet, level=level, mode=mode
        )

    return out


# ============================================================================
# 便捷函数: 批量评估
# ============================================================================

def evaluate_baselines(clean, noisy, dt=0.004, dx=25.0,
                       v_gr_max=1200.0, wavelet='db8'):
    """
    对一批测试数据同时跑所有传统基线

    参数:
        clean: (N, H, W) 干净数据
        noisy: (N, H, W) 含噪数据

    返回:
        dict: {method_name: {'denoised': (N,H,W), 'snr_gain': [...], 'ssim': [...]}}
    """
    from metrics import compute_snr, compute_ssim

    N = len(clean)
    results = {}

    # ---- F-K 滤波 ----
    fk_out = np.zeros_like(clean)
    for i in range(N):
        fk_out[i] = fk_filter(noisy[i], dt=dt, dx=dx, v_gr_max=v_gr_max)
    results['FK Filter'] = {
        'denoised': fk_out,
        'snr_gain': [compute_snr(clean[i], fk_out[i]) - compute_snr(clean[i], noisy[i])
                     for i in range(N)],
        'ssim': [compute_ssim(clean[i], fk_out[i]) for i in range(N)],
    }

    # ---- 小波阈值 ----
    wv_out = np.zeros_like(clean)
    for i in range(N):
        wv_out[i] = wavelet_denoise(noisy[i], wavelet=wavelet, level=4, mode='soft')
    results['Wavelet'] = {
        'denoised': wv_out,
        'snr_gain': [compute_snr(clean[i], wv_out[i]) - compute_snr(clean[i], noisy[i])
                     for i in range(N)],
        'ssim': [compute_ssim(clean[i], wv_out[i]) for i in range(N)],
    }

    return results


# ============================================================================
# 快速验证
# ============================================================================

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    print("Testing traditional baselines...")

    H, W = 256, 128
    np.random.seed(42)
    t = np.linspace(0, 4 * np.pi, H).reshape(-1, 1)
    x = np.linspace(0, 2 * np.pi, W).reshape(1, -1)

    clean = 0.5 * np.sin(t + 0.3 * x) + 0.3 * np.sin(2 * t - 0.2 * x)

    # 合成地滚波 (低视速度)
    gr = np.zeros((H, W))
    for i in range(W):
        gr[:, i] = 0.6 * np.sin(2 * np.pi * 0.03 * np.arange(H) + 0.2 * i)
    noise = 0.15 * np.random.randn(H, W)
    noisy = clean + gr + noise

    def _snr(c, n):
        return 10 * np.log10(np.var(c) / (np.var(c - n) + 1e-10))

    # FK 滤波
    fk_out = fk_filter(noisy, dt=0.004, dx=25.0, v_gr_max=800)
    print(f"  FK Filter:  SNR in={_snr(clean, noisy):.1f}, out={_snr(clean, fk_out):.1f} dB")

    # 小波阈值
    try:
        wv_out = wavelet_denoise(noisy)
        print(f"  Wavelet:    SNR in={_snr(clean, noisy):.1f}, out={_snr(clean, wv_out):.1f} dB")
    except ImportError:
        print("  Wavelet:    [SKIP] pywt not installed")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    vm = np.std(clean) * 3
    items = [
        (axes[0, 0], 'Clean', clean, 'gray'),
        (axes[0, 1], 'Noisy (GR + noise)', noisy, 'gray'),
        (axes[0, 2], 'Ground Roll + Noise', gr + noise, 'gray'),
        (axes[1, 0], 'FK Filter', fk_out, 'gray'),
        (axes[1, 1], 'Wavelet', wv_out if 'wv_out' in dir() else noisy, 'gray'),
        (axes[1, 2], 'FK Residual', noisy - fk_out, 'RdBu'),
    ]
    for ax, title, arr, cmap in items:
        ax.imshow(arr, cmap=cmap, aspect='auto', vmin=-vm, vmax=vm)
        ax.set_title(title); ax.axis('off')
    plt.suptitle('Traditional Seismic Denoising Baselines', fontweight='bold')
    plt.tight_layout(); plt.savefig('baselines_demo.png', dpi=150); plt.close()
    print("  Saved: baselines_demo.png")
