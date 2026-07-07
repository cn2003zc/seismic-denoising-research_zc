"""
================================================================================
 FK Teacher 失效诊断
================================================================================
 FK Filter 在实际测试数据上只有 +0.36 dB, 但验证脚本上是 +7.47 dB。
 诊断: 实际 test_input 的内容 vs FK 教师输出

 可能原因:
   1. test_input 不含 GR (AugmentedDataset 构造问题)
   2. GR 能量远低于预期
   3. FK 教师掩膜与实际 GR 不对齐
   4. 数据归一化问题
================================================================================
"""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fk_teacher import FKTeacher

# 配置
DATA_PATH_CLEAN = '../marmousi_clean_patches.npy'
DATA_PATH_GR = 'marmousi_gr_patches.npy'
DT, DX = 0.004, 25.0
H, W = 256, 256
OUT_DIR = '.'


def main():
    print("=" * 60)
    print("  FK Teacher Failure Diagnosis")
    print("=" * 60)

    # 加载数据
    clean = np.load(DATA_PATH_CLEAN).astype(np.float32)
    gr_data = np.load(DATA_PATH_GR).astype(np.float32)
    print(f"  Clean: {clean.shape}, GR data: {gr_data.shape}")

    # 提取 GR 分量
    gr_component = gr_data - clean  # 纯 GR

    # --- 诊断1: 数据内容 ---
    print("\n[1] Data content analysis:")
    print(f"  Clean std:     {np.mean(np.std(clean, axis=(1,2))):.6f}")
    print(f"  GR data std:   {np.mean(np.std(gr_data, axis=(1,2))):.6f}")
    print(f"  GR component std: {np.mean(np.std(gr_component, axis=(1,2))):.6f}")
    print(f"  GR/Clean ratio: {np.mean(np.std(gr_component, axis=(1,2)))/np.mean(np.std(clean, axis=(1,2))):.4f}")

    # --- 诊断2: FK 教师在纯 GR 上的效果 ---
    print("\n[2] FK Teacher on pure GR component:")
    teacher = FKTeacher(dt=DT, dx=DX, h=H, w=W)
    mask = teacher.fk_mask.numpy()
    print(f"  Mask active bins: {mask.sum():.0f} / {mask.size} ({mask.sum()/mask.size*100:.1f}%)")

    # 取几个样本测试
    n_test = 20
    gr_recovery_rates = []
    signal_leakage_rates = []

    for i in range(n_test):
        gr_true = gr_component[i]
        clean_patch = clean[i]
        noisy = gr_data[i]  # clean + GR

        # FK 教师提取
        x = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).float()
        with torch.no_grad():
            g_teacher = teacher(x).squeeze().numpy()

        # GR 恢复率
        gr_true_energy = np.mean(gr_true ** 2)
        g_teacher_energy = np.mean(g_teacher ** 2)
        if gr_true_energy > 1e-12:
            recovery = np.mean(g_teacher ** 2) / gr_true_energy * 100
        else:
            recovery = 0
        gr_recovery_rates.append(recovery)

        # 信号泄漏
        corr_signal = np.corrcoef(g_teacher.flatten(), clean_patch.flatten())[0, 1]
        signal_leakage_rates.append(abs(corr_signal))

        # SNR
        def snr(s, n):
            return 10 * np.log10(np.mean(s**2) / (np.mean((s-n)**2) + 1e-12))

        snr_before = snr(clean_patch, noisy)
        denoised = noisy - g_teacher
        snr_after = snr(clean_patch, denoised)

        if i < 5:
            print(f"  Sample {i}: GR_std={np.std(gr_true):.4f}, "
                  f"g_teacher_std={np.std(g_teacher):.4f}, "
                  f"recovery={recovery:.1f}%, leak={abs(corr_signal):.4f}, "
                  f"SNR: {snr_before:.2f}→{snr_after:.2f} ({snr_after-snr_before:+.2f})")

    print(f"\n  Average GR recovery: {np.mean(gr_recovery_rates):.1f}%")
    print(f"  Average signal leakage: {np.mean(signal_leakage_rates):.4f}")

    # --- 诊断3: FK 谱分析 ---
    print("\n[3] F-K spectrum analysis:")

    # 计算 GR 的 F-K 谱
    fk_gr = np.zeros((H//2+1, W))
    fk_clean = np.zeros((H//2+1, W))
    fk_noisy = np.zeros((H//2+1, W))
    fk_teacher_out = np.zeros((H//2+1, W))

    for i in range(n_test):
        fk_gr += np.abs(np.fft.fft(np.fft.rfft(gr_component[i], axis=0), axis=1))**2
        fk_clean += np.abs(np.fft.fft(np.fft.rfft(clean[i], axis=0), axis=1))**2
        fk_noisy += np.abs(np.fft.fft(np.fft.rfft(gr_data[i], axis=0), axis=1))**2
        x = torch.from_numpy(gr_data[i]).unsqueeze(0).unsqueeze(0).float()
        with torch.no_grad():
            g = teacher(x).squeeze().numpy()
        fk_teacher_out += np.abs(np.fft.fft(np.fft.rfft(g, axis=0), axis=1))**2

    fk_gr /= n_test
    fk_clean /= n_test
    fk_noisy /= n_test
    fk_teacher_out /= n_test

    # 锥区内能量分布
    freqs = np.fft.rfftfreq(H, DT)
    ks = np.fft.fftfreq(W, DX)
    F, K = np.meshgrid(freqs, ks, indexing='ij')
    apparent_v = np.abs(F) / (np.abs(K) + 1e-12)

    gr_cone_mask = (apparent_v >= 300) & (apparent_v <= 800) & (F >= 5) & (F <= 15)
    signal_mask = apparent_v > 1500

    print(f"  GR cone energy distribution:")
    print(f"    GR component in cone:      {fk_gr[gr_cone_mask].sum()/fk_gr.sum()*100:.1f}%")
    print(f"    Clean signal in cone:      {fk_clean[gr_cone_mask].sum()/fk_clean.sum()*100:.1f}%")
    print(f"    Noisy data in cone:        {fk_noisy[gr_cone_mask].sum()/fk_noisy.sum()*100:.1f}%")
    print(f"    Teacher output in cone:    {fk_teacher_out[gr_cone_mask].sum()/fk_teacher_out.sum()*100:.1f}%")
    print(f"  Signal region energy:")
    print(f"    GR component in signal region: {fk_gr[signal_mask].sum()/fk_gr.sum()*100:.1f}%")
    print(f"    Clean in signal region:        {fk_clean[signal_mask].sum()/fk_clean.sum()*100:.1f}%")
    print(f"    Teacher output in signal region: {fk_teacher_out[signal_mask].sum()/fk_teacher_out.sum()*100:.1f}%")

    # --- 诊断4: 掩膜覆盖率 ---
    print("\n[4] Mask coverage:")
    # GR 能量有多少落在掩膜内?
    teacher_mask_bin = mask > 0.1  # 二值化
    gr_in_mask = fk_gr[teacher_mask_bin].sum()
    gr_total = fk_gr.sum()
    print(f"  GR energy covered by mask: {gr_in_mask/gr_total*100:.1f}%")
    print(f"  Mask covers {teacher_mask_bin.sum()}/{teacher_mask_bin.size} bins ({teacher_mask_bin.sum()/teacher_mask_bin.size*100:.1f}%)")

    # --- 诊断5: 振幅分析 ---
    print("\n[5] Amplitude analysis:")
    print(f"  GR component RMS:    {np.sqrt(np.mean(gr_component[:n_test]**2)):.6f}")
    print(f"  Clean signal RMS:    {np.sqrt(np.mean(clean[:n_test]**2)):.6f}")
    print(f"  Teacher output RMS:  {np.sqrt(np.mean(fk_teacher_out)):.6f}")

    # --- 可视化 ---
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    # 数据示例
    idx = 0
    vm = np.std(gr_data[idx]) * 3
    axes[0, 0].imshow(clean[idx], cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[0, 0].set_title(f'Clean (std={np.std(clean[idx]):.4f})')
    axes[0, 1].imshow(gr_component[idx], cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[0, 1].set_title(f'GR component (std={np.std(gr_component[idx]):.4f})')
    axes[0, 2].imshow(gr_data[idx], cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[0, 2].set_title(f'Clean+GR (std={np.std(gr_data[idx]):.4f})')

    x = torch.from_numpy(gr_data[idx]).unsqueeze(0).unsqueeze(0).float()
    with torch.no_grad():
        g = teacher(x).squeeze().numpy()
    axes[0, 3].imshow(g, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[0, 3].set_title(f'Teacher output (std={np.std(g):.6f})')

    # F-K 谱
    k_shifted = np.fft.fftshift(ks)
    def plot_fk(ax, fk, title):
        fk_s = np.fft.fftshift(fk, axes=1)
        vmax = np.percentile(fk_s, 99)
        ax.imshow(fk_s, aspect='auto', origin='lower',
                  extent=[k_shifted[0], k_shifted[-1], 0, freqs[-1]],
                  cmap='hot', vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Wavenumber (1/m)')
        ax.set_ylabel('Frequency (Hz)')
        for v in [300, 800, 1500]:
            k_line = freqs / v
            ax.plot(k_line, freqs, 'c--', alpha=0.4, linewidth=0.8)
            ax.plot(-k_line, freqs, 'c--', alpha=0.4, linewidth=0.8)

    plot_fk(axes[1, 0], fk_clean, 'Clean F-K')
    plot_fk(axes[1, 1], fk_gr, 'GR component F-K')
    plot_fk(axes[1, 2], fk_noisy, 'Noisy (Clean+GR) F-K')
    plot_fk(axes[1, 3], fk_teacher_out, 'Teacher output F-K')

    plt.suptitle('FK Teacher Failure Diagnosis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fk_teacher_diagnosis.png'), dpi=200, bbox_inches='tight')
    plt.close()

    # --- 判决 ---
    print("\n" + "=" * 60)
    print("  DIAGNOSIS")
    print("=" * 60)

    avg_recovery = np.mean(gr_recovery_rates)
    gr_rms = np.sqrt(np.mean(gr_component[:n_test]**2))
    teacher_rms = np.sqrt(np.mean(fk_teacher_out))

    if avg_recovery < 10:
        print(f"  [ROOT CAUSE] FK Teacher recovers only {avg_recovery:.1f}% of GR energy")
        print(f"  Teacher RMS={teacher_rms:.6f} vs GR RMS={gr_rms:.6f}")
        print(f"  >> Teacher output is near-zero → dual-branch has nothing to learn")
    elif avg_recovery < 30:
        print(f"  [ISSUE] Low GR recovery: {avg_recovery:.1f}%")
    else:
        print(f"  [OK] GR recovery: {avg_recovery:.1f}%")

    print("=" * 60)


if __name__ == '__main__':
    main()
