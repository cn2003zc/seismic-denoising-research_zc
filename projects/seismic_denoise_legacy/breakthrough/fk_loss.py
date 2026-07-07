"""
================================================================================
 F-K Domain Physics Constraint Loss
 地滚波区域的 f-k 域能量最小化约束

 公式: L_fk = || M_gr · F(Y_pred) ||²

 其中:
   F: 2D FFT (时间→频率, 空间→波数)
   M_gr: 地滚波在 f-k 域的扇形掩码 (低频+低视速度区域)
   Y_pred: 去噪网络输出

 物理直觉:
   地滚波在 f-k 域有明确的"指纹"——低频、高波数(低视速度)的扇形区域。
   有效反射信号分布在低波数(高视速度)区域。
   约束去噪结果在地滚波区域的能量最小化 = 网络学会识别并压制地滚波。

 用法:
   from fk_loss import FKLoss
   fk_loss = FKLoss(dt=0.004, dx=25.0).to(device)
   loss_total = mae_loss + lambda_fk * fk_loss(denoised_output)
================================================================================
"""

import torch
import torch.nn as nn
import numpy as np


class FKLoss(nn.Module):
    """
    F-K 域地滚波能量约束损失

    参数:
        dt: 时间采样间隔 (s)
        dx: 道间距 (m)
        v_gr_max: 地滚波最大视速度 (m/s) — 速度低于此值的视为地滚波
        freq_max: 地滚波最大频率 (Hz) — 频率高于此值的不算地滚波
        freq_min: 地滚波最小频率 (Hz)
    """

    def __init__(self, dt: float = 0.004, dx: float = 25.0,
                 v_gr_max: float = 800.0, freq_max: float = 15.0,
                 freq_min: float = 5.0):
        """
        参数 (与 make_groundroll.py 保持一致):
            GR_VEL_MIN=300, GR_VEL_MAX=800  →  v_gr_max=800
            GR_FREQ_MIN=5, GR_FREQ_MAX=15  →  freq 5-15
            之前 v_gr_max=1200/freq=2-20 会误伤有效反射
        """
        super().__init__()
        self.dt = dt
        self.dx = dx
        self.v_gr_max = v_gr_max
        self.freq_max = freq_max
        self.freq_min = freq_min

    def _make_mask(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """
        Gaussian 软掩码 (非硬二值)

        速度维度: v < v_gr_max*0.7 时权重≈1, 超过后平滑衰减
        频率维度: 在 [freq_min, freq_max] 中心权重≈1, 边缘平滑衰减
        软过渡避免梯度不连续, 且不会在 f-k 域产生 ringing
        """
        f_nyq = 1.0 / (2.0 * self.dt)
        k_nyq = 1.0 / (2.0 * self.dx)

        f = torch.linspace(0, f_nyq, H, device=device)
        k = torch.linspace(-k_nyq, k_nyq, W, device=device)
        F, K = torch.meshgrid(f, k, indexing='ij')

        eps = 1e-8
        v_app = torch.abs(F / (K + eps))

        # 速度 Gaussian: 中心 ~0.7*v_gr_max, sigma ~0.3*v_gr_max
        vel_sigma = self.v_gr_max * 0.3
        vel_weight = torch.exp(-0.5 * ((v_app - self.v_gr_max * 0.6) /
                                        vel_sigma).clamp(min=0).pow(2))

        # 频率 Gaussian: 中心在 [freq_min, freq_max] 中点
        freq_center = (self.freq_min + self.freq_max) / 2.0
        freq_sigma = (self.freq_max - self.freq_min) / 2.0
        freq_weight = torch.exp(-0.5 * ((F - freq_center) / freq_sigma).pow(2))

        mask = vel_weight * freq_weight
        mask[0, :] = 0  # DC 不约束

        return mask

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        """
        F-K 地滚波约束损失 (归一化版)

        L_fk = GR_region_energy / total_energy
        loss 范围 [0, 1], lambda=0.05 起调
        """
        B, C, H, W = output.shape
        device = output.device

        mask = self._make_mask(H // 2 + 1, W, device)

        output_f32 = output.float()

        loss = 0.0
        for b in range(B):
            x = output_f32[b, 0]

            X_f = torch.fft.rfft(x, dim=0)
            X_fk = torch.fft.fft(X_f, dim=1)
            X_fk = torch.fft.fftshift(X_fk, dim=1)

            mag_sq = torch.abs(X_fk).pow(2)

            # GR 能量占比: 范围 [0, 1], lambda 调节直观
            total_energy = mag_sq.sum() + 1e-8
            gr_energy = (mag_sq * mask).sum()
            loss = loss + gr_energy / total_energy

        return loss / B


# ============================================================================
# 快速验证
# ============================================================================

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    print("Testing F-K Loss...")

    # 模拟数据
    H, W = 256, 128
    t = torch.linspace(0, 4 * np.pi, H).view(-1, 1)
    x = torch.linspace(0, 2 * np.pi, W).view(1, -1)

    # 干净反射信号 (低波数)
    clean = 0.5 * torch.sin(t + 0.3 * x) + 0.3 * torch.sin(2 * t - 0.2 * x)

    # 地滚波 (高波数, 低频率)
    gr = torch.zeros(H, W)
    for i in range(W):
        k_gr = 0.15 * (i / W)  # 视速度随偏移距变化
        gr[:, i] = 0.8 * torch.sin(2 * np.pi * 0.02 * torch.arange(H) + k_gr * i)

    noisy = clean + gr
    denoised_bad = noisy.clone()  # 没有去噪 → 应该高 loss
    denoised_good = clean.clone()  # 完美去噪 → 应该低 loss

    fk = FKLoss(dt=0.004, dx=25.0, v_gr_max=800)

    loss_bad = fk(denoised_bad.unsqueeze(0).unsqueeze(0))
    loss_good = fk(denoised_good.unsqueeze(0).unsqueeze(0))

    print(f"  FK Loss (未去噪, 含地滚波): {loss_bad.item():.6f}")
    print(f"  FK Loss (完美去噪):         {loss_good.item():.6f}")
    print(f"  损失比: {loss_bad.item() / (loss_good.item() + 1e-8):.1f}x")
    print(f"  {'[PASS] FK Loss 有效' if loss_bad > loss_good else '[FAIL]'}")

    # 可视化 f-k 掩码
    mask = fk._make_mask(H // 2 + 1, W, torch.device('cpu'))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # 干净信号 fk
    X_clean = torch.fft.fftshift(torch.fft.fft(torch.fft.rfft(clean, dim=0), dim=1), dim=1)
    axes[0].imshow(torch.log1p(torch.abs(X_clean)), cmap='jet', aspect='auto')
    axes[0].set_title('Clean Signal f-k Spectrum')

    # 含地滚波 fk
    X_noisy = torch.fft.fftshift(torch.fft.fft(torch.fft.rfft(noisy, dim=0), dim=1), dim=1)
    axes[1].imshow(torch.log1p(torch.abs(X_noisy)), cmap='jet', aspect='auto')
    axes[1].set_title('Noisy (with GR) f-k Spectrum')

    # 掩码
    axes[2].imshow(mask, cmap='hot', aspect='auto')
    axes[2].set_title('Ground Roll f-k Mask')

    for ax in axes:
        ax.set_xlabel('Wavenumber k'); ax.set_ylabel('Frequency f')
    plt.suptitle('F-K Domain Ground Roll Constraint', fontweight='bold')
    plt.tight_layout(); plt.savefig('fk_loss_demo.png', dpi=200); plt.close()
    print('[Save] fk_loss_demo.png')
