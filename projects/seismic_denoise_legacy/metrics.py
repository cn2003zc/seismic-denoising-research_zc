"""
================================================================================
 去噪效果评估指标模块
================================================================================

 包含 5 个核心评估维度：

   1. MSE  — 均方误差（越小越好）
      衡量去噪结果与干净信号之间的逐像素平均差异

   2. SNR  — 信噪比 in dB（越大越好）★ 地震领域最重要指标
      SNR = 10 * log10(信号能量 / 噪声能量)
      直观理解：每提升 3 dB 意味着噪声功率减半

   3. PSNR — 峰值信噪比 in dB（越大越好）
      用信号动态范围替代信号能量，对振幅缩放不敏感
      PSNR = 10 * log10(动态范围² / MSE)

   4. SSIM — 结构相似度（0~1，越大越好）
      衡量去噪后是否保留了原始信号的结构纹理
      不关注逐像素误差，关注"看起来像不像"

   5. 残差泄漏分析 — 信号保真度检查
      检查被网络删除的"噪声"中是否混入了有效信号

 注意：所有函数输入为 numpy array，形状为 (H, W)
================================================================================
"""

import numpy as np
from skimage.metrics import structural_similarity as ssim


# ============================================================================
# 基本指标函数
# ============================================================================

def compute_mse(clean: np.ndarray, denoised: np.ndarray) -> float:
    """
    均方误差 (Mean Squared Error)

    公式：MSE = (1/N) * Σ (clean - denoised)²

    解读：
      - 0 表示完美去噪
      - 越小越好
      - 与信号幅值的平方成正比 → 不同振幅级别的数据不能直接比较 MSE
      - 训练时使用的 Loss 函数就是 MSE

    参数:
        clean    : 干净参考信号 (H, W)
        denoised : 去噪结果     (H, W)

    返回:
        float: 均方误差值
    """
    return float(np.mean((clean - denoised) ** 2))


def compute_snr(clean: np.ndarray, denoised: np.ndarray) -> float:
    """
    信噪比 (Signal-to-Noise Ratio) in decibels (dB)

    公式：
      SNR = 10 * log10( ||clean||² / ||clean - denoised||² )
          = 10 * log10( 信号的平均功率 / 噪声的平均功率 )

    解读：
      - SNR = 0 dB  : 信号和噪声能量相等 → 糟糕
      - SNR = 10 dB : 信号能量是噪声的 10 倍 → 一般
      - SNR = 20 dB : 信号能量是噪声的 100 倍 → 很好
      - SNR = 30 dB : 信号能量是噪声的 1000 倍 → 优秀
      - SNR > 40 dB : 几乎看不出噪声

    关键理解：
      这是地震数据处理中最重要的量化指标。
      和 PSNR 的区别在于分母：SNR 用"信号能量"归一化，PSNR 用"峰值动态范围"归一化。
      在地震数据中，信号能量可能很小（弱反射），因此 SNR 比 PSNR 更有物理意义。

    参数:
        clean    : 干净参考信号 (H, W)
        denoised : 去噪结果     (H, W)

    返回:
        float: SNR 值 (dB)，越大越好
    """
    signal_power = np.mean(clean ** 2)  # 信号的平均功率（用二阶矩估计）
    noise_power  = np.mean((clean - denoised) ** 2)  # 残余噪声的平均功率

    if noise_power < 1e-12:
        # 噪声几乎为 0 → 几乎完美去噪
        return 100.0

    return float(10.0 * np.log10(signal_power / noise_power))


def compute_psnr(clean: np.ndarray, denoised: np.ndarray) -> float:
    """
    峰值信噪比 (Peak Signal-to-Noise Ratio) in dB

    公式：
      PSNR = 10 * log10( (max - min)² / MSE )

    与 SNR 的区别：
      - SNR 用 "平均信号功率" 做归一化 → 对弱信号区域更敏感
      - PSNR 用 "信号动态范围" 做归一化 → 对强振幅区域更敏感
      - 在地震数据中，两者各有意义，一般同时报告

    参数:
        clean    : 干净参考信号 (H, W)
        denoised : 去噪结果     (H, W)

    返回:
        float: PSNR 值 (dB)，越大越好
    """
    mse = compute_mse(clean, denoised)
    if mse < 1e-12:
        return 100.0

    # 动态范围 = 最大值 - 最小值（地震信号可正可负）
    data_range = clean.max() - clean.min()
    return float(10.0 * np.log10(data_range ** 2 / mse))


def compute_ssim(clean: np.ndarray, denoised: np.ndarray) -> float:
    """
    结构相似度 (Structural Similarity Index)

    公式（简化理解）：
      SSIM = f(亮度相似度, 对比度相似度, 结构相似度)
      三个分量分别衡量：均值偏差、方差偏差、协方差结构

    解读：
      - SSIM = 1.0 : 两张图完全一样
      - SSIM > 0.9 : 结构保真度很好
      - SSIM > 0.7 : 尚可，但有一定结构损失
      - SSIM < 0.5 : 结构损失严重

    为什么需要 SSIM：
      MSE 和 SNR 都是逐像素的，完全忽略空间结构。
      例如：把图像平移 1 个像素，MSE 可能很大，但人眼看起来几乎一样。
      SSIM 专门捕捉这种"看起来像不像"的结构信息。
      对于地震数据，断层、尖灭、河道等精细结构是解释的核心目标，
      SSIM 高说明这些结构被保留了。

    参数:
        clean    : 干净参考信号 (H, W)
        denoised : 去噪结果     (H, W)

    返回:
        float: SSIM 值 (0~1)，越大越好
    """
    data_range = clean.max() - clean.min()
    if data_range < 1e-12:
        data_range = 1.0
    return float(ssim(clean, denoised, data_range=data_range))


# ============================================================================
# 残差泄漏分析
# ============================================================================

def compute_residual_leakage(clean: np.ndarray, denoised: np.ndarray,
                              noisy: np.ndarray) -> dict:
    """
    残差泄漏分析：检查去噪过程是否误删了有效信号

    关键概念：
      removed_noise = noisy - denoised  （网络认为的"噪声"）
      理想情况：removed_noise 只包含随机噪声，与 clean 完全无关
      糟糕情况：removed_noise 中包含 clean 的结构特征 → 信号泄漏！

    两个诊断指标：

    1. 相关系数 (correlation_with_signal)：
       corr(removed_noise, clean)
       - 接近 0  → 去除的确实是纯噪声，没有泄漏
       - 接近 ±1 → 严重泄漏！去除的"噪声"中包含了有效信号

    2. 去除能量占比 (removed_energy_pct)：
       100 * ||removed_noise||² / ||noisy||²
       - 衡量去噪的"力度"——去除了总能量的百分之多少
       - 太高（>80%）可能意味着过度去噪
       - 太低（<5%）可能意味着去噪不足

    参数:
        clean    : 干净参考信号 (H, W)
        denoised : 去噪结果     (H, W)
        noisy    : 含噪输入     (H, W)

    返回:
        dict: {'correlation_with_signal': float, 'removed_energy_pct': float}
    """
    removed_noise = noisy - denoised  # (H, W) — 被网络"删除"的部分

    # 皮尔逊相关系数：衡量两个信号的线性相关程度
    # flatten() 将 2D 矩阵展平为 1D，因为相关系数是逐元素计算的
    correlation = float(np.corrcoef(removed_noise.flatten(),
                                    clean.flatten())[0, 1])

    # 去除能量占含噪信号总能量的百分比
    removed_energy_pct = float(100.0 * np.sum(removed_noise ** 2) / np.sum(noisy ** 2))

    return {
        'correlation_with_signal': correlation,
        'removed_energy_pct': removed_energy_pct,
    }


# ============================================================================
# 批量评估接口
# ============================================================================

def evaluate_single_sample(clean: np.ndarray, noisy: np.ndarray,
                            denoised: np.ndarray) -> dict:
    """
    对单个样本计算所有评估指标

    返回字典包含：SNR_before, SNR_after, PSNR, MSE, SSIM, leakage 子字典
    """
    return {
        'SNR_before': compute_snr(clean, noisy),
        'SNR_after':  compute_snr(clean, denoised),
        'PSNR':       compute_psnr(clean, denoised),
        'MSE':        compute_mse(clean, denoised),
        'SSIM':       compute_ssim(clean, denoised),
        'leakage':    compute_residual_leakage(clean, denoised, noisy),
    }


def evaluate_batch(clean_batch: np.ndarray, noisy_batch: np.ndarray,
                   denoised_batch: np.ndarray) -> dict:
    """
    对一批样本 (N, H, W) 计算聚合指标

    返回字典包含各指标的均值 ± 标准差，以及 SNR 提升量

    参数:
        clean_batch    : (N, H, W)  干净参考信号
        noisy_batch    : (N, H, W)  含噪输入
        denoised_batch : (N, H, W)  去噪输出

    返回:
        dict: 聚合后的统计指标
    """
    results = []
    for i in range(len(clean_batch)):
        r = evaluate_single_sample(clean_batch[i], noisy_batch[i],
                                   denoised_batch[i])
        results.append(r)

    # 提取各指标列表
    snr_before = [r['SNR_before'] for r in results]
    snr_after  = [r['SNR_after']  for r in results]
    psnr_vals  = [r['PSNR']       for r in results]
    mse_vals   = [r['MSE']        for r in results]
    ssim_vals  = [r['SSIM']       for r in results]
    corr_vals  = [r['leakage']['correlation_with_signal'] for r in results]

    return {
        'n_samples': len(results),
        # SNR 相关
        'SNR_before_mean': float(np.mean(snr_before)),
        'SNR_before_std':  float(np.std(snr_before)),
        'SNR_after_mean':  float(np.mean(snr_after)),
        'SNR_after_std':   float(np.std(snr_after)),
        'SNR_gain_mean':   float(np.mean([a - b for a, b in zip(snr_after, snr_before)])),
        # 图像质量
        'PSNR_mean': float(np.mean(psnr_vals)),
        'PSNR_std':  float(np.std(psnr_vals)),
        'MSE_mean':  float(np.mean(mse_vals)),
        'MSE_std':   float(np.std(mse_vals)),
        'SSIM_mean': float(np.mean(ssim_vals)),
        'SSIM_std':  float(np.std(ssim_vals)),
        # 残差分析
        'residual_corr_mean': float(np.mean(corr_vals)),
        'residual_corr_std':  float(np.std(corr_vals)),
    }


# ============================================================================
# 格式化报告输出
# ============================================================================

def print_report(m: dict):
    """
    格式化打印评估报告，包含自动诊断意见

    每个指标后面附带一个健康度判定：
      [GOOD] — 指标在健康范围内
      [OK]   — 尚可，但还有优化空间
      [WARN] — 需要关注
      [BAD]  — 严重问题

    诊断阈值基于地震数据处理领域的经验规则：
      - SNR Gain > 5 dB  → 效果显著
      - SNR Gain > 2 dB  → 有效果
      - SNR Gain < 0 dB  → 信号被破坏
      - SSIM > 0.9       → 结构保真度好
      - SSIM < 0.7       → 结构损失严重
      - 残差相关性 < 0.1 → 无信号泄漏
      - 残差相关性 > 0.3 → 严重信号泄漏
    """
    print("\n" + "=" * 60)
    print("     Seismic Denoising Model — Evaluation Report")
    print("=" * 60)
    print(f"  Test samples             : {m['n_samples']}")
    print("-" * 60)
    print(f"  SNR before denoising     : {m['SNR_before_mean']:8.3f} +/- {m['SNR_before_std']:.3f} dB")
    print(f"  SNR after denoising      : {m['SNR_after_mean']:8.3f} +/- {m['SNR_after_std']:.3f} dB")
    print(f"  SNR improvement          : {m['SNR_gain_mean']:+8.3f} dB  *** key metric ***")
    print("-" * 60)
    print(f"  PSNR                     : {m['PSNR_mean']:8.3f} +/- {m['PSNR_std']:.3f} dB")
    print(f"  MSE                      : {m['MSE_mean']:8.6f} +/- {m['MSE_std']:.6f}")
    print(f"  SSIM                     : {m['SSIM_mean']:8.4f} +/- {m['SSIM_std']:.4f}")
    print("-" * 60)
    print(f"  Residual-signal corr     : {m['residual_corr_mean']:8.4f} +/- {m['residual_corr_std']:.4f}  (~0 is best)")
    print("=" * 60)

    # ---- 自动诊断 ----
    ssim_val = m['SSIM_mean']
    snr_gain = m['SNR_gain_mean']
    corr = abs(m['residual_corr_mean'])

    print("\n  Quick interpretation:")

    if snr_gain > 5:
        print(f"    [GOOD] SNR gain = +{snr_gain:.1f} dB — significant denoising effect")
    elif snr_gain > 2:
        print(f"    [OK]   SNR gain = +{snr_gain:.1f} dB — moderate denoising")
    elif snr_gain > 0:
        print(f"    [WEAK] SNR gain = +{snr_gain:.1f} dB — marginal improvement, needs tuning")
    else:
        print(f"    [BAD]  SNR gain = {snr_gain:.1f} dB — model DEGRADES signal! Must retrain.")

    if ssim_val > 0.9:
        print(f"    [GOOD] SSIM = {ssim_val:.3f} — structure well preserved")
    elif ssim_val > 0.7:
        print(f"    [OK]   SSIM = {ssim_val:.3f} — moderate structure preservation")
    else:
        print(f"    [BAD]  SSIM = {ssim_val:.3f} — severe structure loss, check training")

    if corr < 0.1:
        print(f"    [GOOD] Residual corr = {corr:.3f} — negligible signal leakage")
    elif corr < 0.3:
        print(f"    [WARN] Residual corr = {corr:.3f} — mild signal leakage detected")
    else:
        print(f"    [BAD]  Residual corr = {corr:.3f} — severe signal leakage! "
              f"Network is removing signal along with noise.")
    print()
