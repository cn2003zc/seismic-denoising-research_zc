"""
================================================================================
 FK Teacher: 物理引导的伪标签生成器
================================================================================
 核心: FK 滤波器作为 Teacher, 生成 GR 伪标签。
 与 FK Loss 的根本区别:
   - FK Loss:   FK(output) → Mask → Loss → Gradient → Network (梯度路径, 已证明失败)
   - FK Teacher: Input → FK 滤波 → Pseudo Label → Loss(target) (监督路径, 本模块)

 设计要点 (kill-switch 实证支持):
   1. GR 锥区 (v<800m/s, 5-15Hz) 含 64.1% 噪声能量, 仅 0.1% 信号能量
      → 锥区内 FK 滤波器可靠, 可作为教师
   2. 信号区 (v>1500m/s) 含 98.9% 信号能量
      → 信号区不施加教师约束, 留给 N2N 自监督
   3. Wiener Oracle 在 GR 上可达 +18.6 dB
      → 物理先验上限远高于 N2N 的 +8 dB, 有充足"教学空间"

 锥区掩膜参数 (与 make_groundroll.py 对齐, 修正 memory 中的 v_gr_max=1200 错误):
   GR 速度: 300-800 m/s
   GR 频率: 5-15 Hz
================================================================================
"""

import torch
import torch.nn as nn
import numpy as np


class FKTeacher(nn.Module):
    """
    可微 F-K 域物理滤波器, 作为 GR 分支的教师。

    工作流程:
      1. 输入 → 2D FFT (rfft 沿时间, fft 沿空间)
      2. 应用锥区掩膜 (保留 GR 锥区能量, 压制信号区)
         - GR 锥区: 视速度 v < v_max 且 freq 在 [f_min, f_max]
         - 信号区: v > v_signal_threshold (不滤波, 保护反射)
      3. 逆 FFT → GR 伪标签

    掩膜设计 (Selective Trust):
      - GR 锥区内: 保留 (mask=1), 这是教师要教的内容
      - 信号区内: 置零 (mask=0), 不信任 FK, 留给 N2N
      - 过渡带: 软边缘 (高斯过渡), 避免截断伪影

    输出: GR 伪标签 g_teacher, 形状与输入相同
    """

    def __init__(self, dt=0.004, dx=25.0, h=256, w=256,
                 gr_vel_min=300, gr_vel_max=800,
                 gr_freq_min=5, gr_freq_max=15,
                 signal_vel_threshold=1500,
                 transition_width=0.3):
        """
        Args:
            dt, dx: 采样间隔
            h, w: patch 尺寸
            gr_vel_min, gr_vel_max: GR 相速度范围 (m/s)
            gr_freq_min, gr_freq_max: GR 频率范围 (Hz)
            signal_vel_threshold: 信号区视速度阈值 (m/s), 高于此值不滤波
            transition_width: 软边缘过渡带宽度 (归一化, 0=硬掩膜)
        """
        super().__init__()
        self.dt = dt
        self.dx = dx
        self.h = h
        self.w = w
        self.gr_vel_min = gr_vel_min
        self.gr_vel_max = gr_vel_max
        self.gr_freq_min = gr_freq_min
        self.gr_freq_max = gr_freq_max
        self.signal_vel_threshold = signal_vel_threshold
        self.transition_width = transition_width

        # 预计算锥区掩膜 (不参与训练, 固定物理先验)
        mask = self._build_cone_mask()
        self.register_buffer('fk_mask', mask, persistent=False)

    def _build_cone_mask(self):
        """
        构建 F-K 域锥区掩膜。

        掩膜值:
          1.0 = GR 锥区 (保留, 教师可信)
          0.0 = 信号区 (置零, 留给 N2N)
          过渡 = 软边缘

        视速度 v = f / |k|
        GR 锥区: gr_vel_min < v < gr_vel_max 且 gr_freq_min < f < gr_freq_max
        信号区: v > signal_vel_threshold
        """
        freqs = np.fft.rfftfreq(self.h, self.dt)  # (n_freq,) >= 0
        ks = np.fft.fftfreq(self.w, self.dx)       # (w,) 可正可负

        F, K = np.meshgrid(freqs, ks, indexing='ij')  # (n_freq, w)
        # 视速度 (避免除零)
        apparent_v = np.abs(F) / (np.abs(K) + 1e-12)

        # --- GR 锥区掩膜 ---
        # 条件1: 频率在 GR 频带内
        freq_mask = (F >= self.gr_freq_min) & (F <= self.gr_freq_max)
        # 条件2: 视速度在 GR 速度范围内
        vel_mask = (apparent_v >= self.gr_vel_min) & (apparent_v <= self.gr_vel_max)
        gr_cone = freq_mask & vel_mask

        # --- 信号区掩膜 ---
        signal_region = apparent_v > self.signal_vel_threshold

        # --- 软过渡 ---
        if self.transition_width > 0:
            # GR 锥区: 用高斯软边缘
            # 距离锥区边界的归一化距离
            v_center = (self.gr_vel_min + self.gr_vel_max) / 2
            v_half_width = (self.gr_vel_max - self.gr_vel_min) / 2
            f_center = (self.gr_freq_min + self.gr_freq_max) / 2
            f_half_width = (self.gr_freq_max - self.gr_freq_min) / 2

            # 归一化距离 (0=中心, 1=边界)
            v_dist = np.abs(apparent_v - v_center) / (v_half_width + 1e-12)
            f_dist = np.abs(F - f_center) / (f_half_width + 1e-12)
            # 椭圆距离
            ellip_dist = np.sqrt(v_dist**2 + f_dist**2)

            # 高斯衰减: 中心=1, 边界≈0.6, 远处→0
            gr_soft = np.exp(-0.5 * (np.clip(ellip_dist, 0, 3) / 1.0)**2)

            # 信号区强制为 0
            mask = gr_soft * (1 - signal_region.astype(float))
            # 低频低波数区 (DC 附近) 也置零, 避免直流泄漏
            mask[F < 1.0] = 0.0
        else:
            # 硬掩膜
            mask = gr_cone.astype(float) * (1 - signal_region.astype(float))
            mask[F < 1.0] = 0.0

        return torch.from_numpy(mask).float()

    def forward(self, x):
        """
        生成 GR 伪标签。

        Args:
            x: [B, 1, H, W] 含噪输入 (含 GR + 信号 + 随机噪声)

        Returns:
            g_teacher: [B, 1, H, W] GR 伪标签 (锥区内的 GR 能量)
        """
        B = x.shape[0]
        # 展平 batch 维度
        x_flat = x.squeeze(1)  # [B, H, W]

        # 2D FFT: rfft 沿时间/H (dim=-2 → n_freq), fft 沿空间/W (dim=-1 → w)
        X_fk = torch.fft.fft(torch.fft.rfft(x_flat, dim=-2), dim=-1)  # [B, n_freq, w]

        # 应用锥区掩膜 (广播)
        mask = self.fk_mask.unsqueeze(0)  # [1, n_freq, w]
        G_fk = X_fk * mask

        # 逆 FFT: ifft 沿空间/W (dim=-1), irfft 沿时间/H (dim=-2, n=H)
        g_teacher = torch.fft.irfft(torch.fft.ifft(G_fk, dim=-1), n=self.h, dim=-2)  # [B, H, W]

        return g_teacher.unsqueeze(1)  # [B, 1, H, W]

    def get_mask_visualization(self):
        """返回掩膜用于可视化 (numpy)"""
        return self.fk_mask.cpu().numpy()


class FKTeacherDecomposer(nn.Module):
    """
    FK 教师 + 分解器: 将输入分解为 GR 分支和信号分支的伪标签。

    用于双分支训练:
      g_teacher = FK_cone_filter(x)     # GR 伪标签 (锥区内)
      s_teacher = x - g_teacher          # 信号伪标签 (x 减去 GR)

    注意: s_teacher 不是干净信号, 仍含随机噪声。
    但它去除了 GR, 因此比原始输入更适合作为 N2N 的目标。
    这是 "Physics-guided Target Generation" 的核心。
    """
    def __init__(self, **kwargs):
        super().__init__()
        self.fk_teacher = FKTeacher(**kwargs)

    def forward(self, x):
        """
        Args:
            x: [B, 1, H, W] 含噪输入

        Returns:
            g_teacher: [B, 1, H, W] GR 伪标签
            s_teacher: [B, 1, H, W] 信号伪标签 (x - g_teacher)
        """
        g_teacher = self.fk_teacher(x)
        s_teacher = x - g_teacher
        return g_teacher, s_teacher


# ============================================================================
# 验证
# ============================================================================
if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    print("=" * 60)
    print("  FK Teacher — Sanity Check")
    print("=" * 60)

    # 构造测试数据: 干净信号 + GR + 噪声
    h, w = 256, 256
    dt, dx = 0.004, 25.0

    # 模拟反射信号 (高视速度, 双曲同相轴)
    t = np.arange(h) * dt
    x_pos = np.arange(w) * dx
    T, X = np.meshgrid(t, x_pos, indexing='ij')
    signal = 0.5 * np.sin(2 * np.pi * 30 * (T - X / 2500))  # v=2500 m/s

    # 模拟 GR (低视速度)
    gr = 0.8 * np.sin(2 * np.pi * 10 * (T - X / 500))  # v=500 m/s, f=10Hz
    gr *= np.exp(-T * 2)  # 深度衰减

    # 随机噪声
    noise = 0.1 * np.random.randn(h, w)

    # 含噪输入
    noisy = signal + gr + noise

    # FK 教师
    teacher = FKTeacher(dt=dt, dx=dx, h=h, w=w)

    # 生成伪标签
    x_tensor = torch.from_numpy(noisy).float().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        g_teacher = teacher(x_tensor).squeeze().numpy()
        s_teacher = (x_tensor.squeeze() - torch.from_numpy(g_teacher)).numpy()

    print(f"  Input shape: {x_tensor.shape}")
    print(f"  GR teacher shape: {g_teacher.shape}")
    print(f"  Mask sum: {teacher.fk_mask.sum().item():.1f} / {teacher.fk_mask.numel()} bins")
    print(f"  GR teacher energy: {np.mean(g_teacher**2):.6f}")
    print(f"  Signal teacher energy: {np.mean(s_teacher**2):.6f}")

    # 验证: g_teacher 应主要含 GR, 不含信号
    gr_residual = gr - g_teacher
    print(f"\n  GR recovery: {np.mean(g_teacher**2)/np.mean(gr**2)*100:.1f}% of true GR energy")
    print(f"  Signal leakage in g_teacher: {np.corrcoef(g_teacher.flatten(), signal.flatten())[0,1]:.4f} (should be ~0)")

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    vm = np.std(noisy) * 3

    axes[0, 0].imshow(signal, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[0, 0].set_title('True Signal (v=2500 m/s)')
    axes[0, 1].imshow(gr, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[0, 1].set_title('True Ground Roll (v=500 m/s)')
    axes[0, 2].imshow(noisy, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[0, 2].set_title('Noisy Input')

    axes[1, 0].imshow(g_teacher, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[1, 0].set_title('FK Teacher: GR Pseudo-Label')
    axes[1, 1].imshow(s_teacher, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[1, 1].set_title('Signal Teacher (x - g_teacher)')
    axes[1, 2].imshow(gr - g_teacher, cmap='RdBu', aspect='auto', vmin=-vm/2, vmax=vm/2)
    axes[1, 2].set_title('GR Residual (true - teacher)')

    plt.suptitle('FK Teacher Validation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('fk_teacher_validation.png', dpi=200)
    plt.close()
    print("\n  Saved: fk_teacher_validation.png")
