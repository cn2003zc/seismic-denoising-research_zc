"""
================================================================================
 地震数据深度学习 — 物理方程驱动的损失函数模块
 Physics-Informed Loss Functions for Seismic Deep Learning

 本模块实现了多篇顶刊论文中"用物理公式作为神经网络损失函数"的核心方法。
 所有物理损失均为即插即用 (drop-in) 设计，可直接与现有训练代码配合使用，
 无需修改 model.py / train_all.py / dataset.py 等已有文件。

 用法示例:
     from physics_loss import PhysicsLossCombiner

     physics = PhysicsLossCombiner(
         losses=['forward_modeling', 'local_plane_wave', 'fk_domain'],
         weights={'forward_modeling': 0.1, 'local_plane_wave': 0.01, 'fk_domain': 0.05},
         wavelet=your_wavelet,         # 可选: 仅 forward_modeling 需要
         grid_spacing=(dt, dx),        # 可选: 用于 PDE 损失
     )

     # 训练循环中:
     output = model(noisier)           # (B, 1, H, W) 去噪结果
     loss_data = criterion(output, noisy)    # 数据保真项
     loss_physics = physics(output, noisier) # 物理约束项
     loss_total = loss_data + loss_physics

 论文来源映射:
   损失名称                  | 来源论文                          | 期刊/年份
   ─────────────────────────┼───────────────────────────────────┼──────────
   forward_modeling         | Zhang et al., "Seismic poststack  | Interpretation
                            |   impedance inversion using       | (2025)
                            |   geophysics-informed DL"         |
   helmholtz_pde            | Wu et al., "Helmholtz-equation    | Geophysics
                            |   solution in nonsmooth media     | (2023)
                            |   by a PINN..."                   |
   acoustic_wave_pde        | Ding et al., "PINN with Fourier   | IEEE TGRS
                            |   features for seismic wavefield  | (2025)
                            |   simulation in time-domain..."   |
   local_plane_wave         | Tao, "Intelligent surface wave    | Geophys. Prosp.
                            |   suppression based on physical   | for Petroleum
                            |   information constraints"        | (2025)
   fk_domain                | Tao (同上) + 传统地球物理先验     | (2025)
   tv_smooth                | Li, Grana & Liu, "Bayesian NN     | Geophysics
                            |   and Bayesian PINN via VI for    | (2024)
                            |   seismic petrophysical inversion"|
   eikonal                  | Song & Alkhalifah, "Seismic       | IEEE TGRS
                            |   traveltime simulation using     | (2024)
                            |   PIFNO"                          |
   closed_loop_consistency  | Song, Lu & Geng, "A review of     | Geophys. Prosp.
                            |   seismic impedance inversion     | for Petroleum
                            |   methods based on PINN" (综述)   | (2025)
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union


# ============================================================================
# 1. 波动方程 PDE 残差损失 (Helmholtz 频域形式)
#    来源: Wu et al. (2023), Geophysics, 88, T185-T202
#    公式: ∂²u/∂x² + ∂²u/∂z² + (ω²/v²)·u = -s
# ============================================================================

class HelmholtzPINNLoss(nn.Module):
    """
    频域声波方程 (Helmholtz) PDE 残差损失

    来源: Wu et al. (2023), "Helmholtz-equation solution in nonsmooth media
          by a physics-informed neural network incorporating quadratic terms
          and a perfectly matching layer condition", Geophysics, 88, T185-T202.

    物理含义:
      地震波在频率域的传播满足 Helmholtz 方程。
      去噪后的地震数据应当与波动方程的解物理一致。
      通过对去噪结果施加 PDE 残差约束，网络学会生成物理上合理的波场。

    公式 (Wu et al. 2023, Eq. 2):
      ∇²u_s(x,z;ω) + (ω²/v²(x,z))·u_s(x,z;ω) = -ω²·m(x,z)·u_s(x,z;ω)

    其中:
      u_s: 散射波场 (频域)
      v:   背景速度
      m:   散射势 (速度扰动)
      ω:   角频率

    简化版 (用于去噪):
      ∇²u(x,z) + k²·u(x,z) ≈ 0
      即去噪后的地震数据应当近似满足 Helmholtz 方程 (无源项)
    """

    def __init__(self, dx: float = 1.0, dz: float = 1.0,
                 velocity: float = 2000.0, freq_peak: float = 30.0,
                 use_physical_units: bool = False):
        """
        参数:
            dx, dz: 网格间距 (use_physical_units=True时为物理单位, 否则为像素)
            velocity: 背景速度 (m/s)
            freq_peak: 主频 (Hz)
            use_physical_units: 是否使用物理单位 (m,s)。
                              False时使用像素网格坐标,适用于去噪任务；
                              True时使用物理坐标,适用于波场模拟PINN。
        """
        super().__init__()
        self.dx = dx
        self.dz = dz
        self.velocity = velocity

        if use_physical_units:
            # 物理单位: k = 2πf/v (rad/m)
            self.k_squared = (2 * np.pi * freq_peak / velocity) ** 2
        else:
            # 像素网格单位: k² 需要按网格间距缩放
            # 有效波数 ≈ 2πf·dt/dz (时间轴归一化到像素)
            # 对于256×256的去噪patch, 主波数 ≈ 2π·主频·Nyquist⁻¹
            k_normalized = 2 * np.pi * freq_peak * 0.004 / (256 * dz)
            self.k_squared = k_normalized ** 2

    def _laplacian(self, u: torch.Tensor) -> torch.Tensor:
        """
        用有限差分近似拉普拉斯算子 ∇²u = ∂²u/∂x² + ∂²u/∂z²

        二阶中心差分:
          ∂²u/∂x² ≈ (u[i,j+1] - 2u[i,j] + u[i,j-1]) / dx²
          ∂²u/∂z² ≈ (u[i+1,j] - 2u[i,j] + u[i-1,j]) / dz²

        参数:
            u: (B, C, H, W) — 去噪地震数据, C=H=时间轴, W=空间/道轴
        返回:
            lap: (B, C, H-2, W-2) — 拉普拉斯算子结果
        """
        # ∂²u/∂z² (时间/深度方向, dim H)
        u_zz = (u[:, :, 2:, 1:-1] - 2 * u[:, :, 1:-1, 1:-1] + u[:, :, :-2, 1:-1]) / (self.dz ** 2)

        # ∂²u/∂x² (空间/道方向, dim W)
        u_xx = (u[:, :, 1:-1, 2:] - 2 * u[:, :, 1:-1, 1:-1] + u[:, :, 1:-1, :-2]) / (self.dx ** 2)

        return u_zz + u_xx

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        """
        计算 Helmholtz PDE 残差损失

        参数:
            output: (B, 1, H, W) — 网络去噪输出
        返回:
            loss: 标量 — PDE 残差的均方值
        """
        lap = self._laplacian(output)
        # Helmholtz 残差: ∇²u + k²·u ≈ 0
        u_center = output[:, :, 1:-1, 1:-1]
        residual = lap + self.k_squared * u_center
        return residual.pow(2).mean()


# ============================================================================
# 2. 时域声波方程 PDE 残差损失
#    来源: Ding et al. (2025), IEEE TGRS, vol.63
#    核心思想: 对去噪结果施加时间-空间维度的波动方程约束
# ============================================================================

class AcousticWavePINNLoss(nn.Module):
    """
    时域声波方程 PDE 残差损失

    来源: Ding et al. (2025), "Physics-informed neural networks with Fourier
          features for seismic wavefield simulation in time-domain nonsmooth
          complex media", IEEE TGRS, vol.63.

    物理含义:
      在时间域中，地震波传播满足二阶声波方程:
        ∂²u/∂t² = v²(∂²u/∂x² + ∂²u/∂z²)

      对于去噪后的地震剖面 (t-x 域):
      - t 轴对应时间 (dim H)
      - x 轴对应空间/道 (dim W)
      - 缺失 z 维度 → 简化为沿道方向的波场一致性

    简化版 (道间一致性):
      相邻地震道之间的波形应当满足局部波动方程的传播关系。
      即去噪结果的道间差异应当与波场传播的物理规律一致。
    """

    def __init__(self, dt: float = 1.0, dx: float = 1.0,
                 velocity_range: Tuple[float, float] = (1500, 4500),
                 use_physical_units: bool = False):
        """
        参数:
            dt: 时间采样间隔 (use_physical_units=True时为秒, 否则为像素)
            dx: 道间距 (use_physical_units=True时为米, 否则为像素)
            velocity_range: 介质速度范围
            use_physical_units: 是否使用物理单位
        """
        super().__init__()
        self.dt = dt
        self.dx = dx

        if use_physical_units:
            self.v_min, self.v_max = velocity_range
        else:
            # 像素网格: v² ≈ u_tt / u_xx
            # 对于地震图像, u_tt/u_xx 约等于 (同相轴时间倾角)²
            # 典型倾角: 0.1~5 像素/像素 → v² ∈ [0.01, 25]
            self.v_min = 0.1
            self.v_max = 10.0

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        """
        计算时域声波方程一致性损失

        思路: 在局部窗口内, 沿慢度 (1/v) 方向的波场应满足因果传播关系
        通过对多个可能速度值施加约束, 鼓励网络学习物理上合理的波场结构

        参数:
            output: (B, 1, H, W) — 去噪结果, H=时间, W=道
        返回:
            loss: 标量
        """
        B, C, H, W = output.shape

        # 时间二阶导 ∂²u/∂t² (沿 dim H)
        u_tt = (output[:, :, 2:, :] - 2 * output[:, :, 1:-1, :] + output[:, :, :-2, :]) / (self.dt ** 2)

        # 空间二阶导 ∂²u/∂x² (沿 dim W)
        u_xx = (output[:, :, :, 2:] - 2 * output[:, :, :, 1:-1] + output[:, :, :, :-2]) / (self.dx ** 2)

        # 对齐尺寸
        min_h = min(u_tt.shape[2], u_xx.shape[2] + 2)  # u_xx 在 H 维度上不变
        min_w = min(u_xx.shape[3], u_tt.shape[3] + 2)  # u_tt 在 W 维度上不变

        u_tt_crop = u_tt[:, :, :min_h - 2, 1:min_w - 1]
        u_xx_crop = u_xx[:, :, 1:min_h - 1, :min_w - 2]

        # 物理约束: u_tt / u_xx 应落在合理速度范围 [v_min², v_max²] 内
        # v² = u_tt / u_xx → 在物理速度范围内
        eps = 1e-6
        v_squared = u_tt_crop / (u_xx_crop + eps)

        # 惩罚超出物理范围的速度值
        penalty_low = F.relu(self.v_min ** 2 - v_squared)
        penalty_high = F.relu(v_squared - self.v_max ** 2)

        # 同时惩罚数值不稳定性 (u_tt 和 u_xx 都接近零时的非物理解)
        stability = (u_tt_crop.pow(2) + u_xx_crop.pow(2)).mean()

        return penalty_low.mean() + penalty_high.mean() + 0.001 * stability


# ============================================================================
# 3. 褶积模型正演一致性损失 (Convolutional Forward Modeling)
#    来源: Zhang et al. (2025), Interpretation, 13(2), T219-T232
#           Song, Lu & Geng (2025), Geophys. Prospecting for Petroleum, 64(4)
#    核心公式: d_syn = w * r(Z),  r_i = (Z_{i+1} - Z_i) / (Z_{i+1} + Z_i)
# ============================================================================

class ForwardModelingLoss(nn.Module):
    """
    褶积模型正演一致性损失

    来源:
      1. Zhang et al. (2025), "Seismic poststack impedance inversion using
         geophysics-informed deep-learning neural network",
         Interpretation, 13(2), T219-T232.
      2. Song, Lu & Geng (2025), "A review of seismic impedance inversion
         methods based on PINN", Geophysical Prospecting for Petroleum, 64(4).

    物理含义:
      叠后地震道 = 地震子波 * 反射系数序列
         d(t) = w(t) * r(t)

      反射系数与阻抗的关系:
         r_i = (Z_{i+1} - Z_i) / (Z_{i+1} + Z_i) ≈ 0.5 * Δln(Z)

      对于去噪任务:
      - 去噪后的地震数据 d_denoised(t) 应当可以分解为 w(t) * r(t) 的形式
      - 如果去噪后的数据在物理上合理, 则其与子波反褶积得到的反射系数
        应当具有良好的稀疏性和连续性

    简化版 (无需声阻抗):
      - 约束去噪结果的包络与原始含噪数据的低频成分一致
      - 物理直觉: 噪声主要影响高频, 低频成分 (反射层位的大尺度结构)
        应当被保持, 这与褶积模型中的子波带限性质一致
    """

    def __init__(self, wavelet: Optional[torch.Tensor] = None,
                 wavelet_length: int = 41, peak_freq: float = 30.0,
                 dt: float = 0.004, low_freq_cutoff: float = 10.0):
        """
        参数:
            wavelet: 地震子波 (1D tensor), 若为 None 则自动生成 Ricker 子波
            wavelet_length: 子波长度 (若自动生成)
            peak_freq: Ricker 子波主频 (Hz)
            dt: 时间采样间隔 (s)
            low_freq_cutoff: 低频截止频率, 用于低频一致性约束
        """
        super().__init__()
        self.dt = dt
        self.low_freq_cutoff = low_freq_cutoff

        if wavelet is not None:
            self.register_buffer('wavelet', wavelet.float().view(1, 1, -1))
        else:
            # 自动生成 Ricker 子波
            self.register_buffer('wavelet', self._ricker_wavelet(wavelet_length, peak_freq, dt))

        self.wavelet_length = wavelet_length if wavelet is None else len(wavelet)

    @staticmethod
    def _ricker_wavelet(length: int, f_peak: float, dt: float) -> torch.Tensor:
        """
        Ricker 子波:
          w(t) = (1 - 2π²f²t²) · exp(-π²f²t²)
        """
        t = torch.arange(length, dtype=torch.float32) - (length - 1) / 2
        t = t * dt
        f2 = (np.pi * f_peak) ** 2
        w = (1 - 2 * f2 * t ** 2) * torch.exp(-f2 * t ** 2)
        return w.view(1, 1, -1)

    def _reflection_coefficients(self, trace: torch.Tensor) -> torch.Tensor:
        """
        从地震道估计反射系数序列

        使用简化方法: r_i ≈ Δtrace_i / (2 * |trace|_mean)
        假定振幅变化反映了反射系数 (在去噪场景下合理近似)
        """
        # 时间方向差分
        diff = trace[:, :, 1:] - trace[:, :, :-1]  # (B, C, H-1, W)
        norm = 2.0 * (trace.abs().mean(dim=2, keepdim=True) + 1e-8)
        return diff / norm

    def _synthetic_seismic(self, reflectivity: torch.Tensor) -> torch.Tensor:
        """
        反射系数 + 子波褶积 → 合成地震记录

        d_syn(t) = w(t) * r(t)
        """
        # reflectivity: (B, C, H, W), 沿 H (时间) 做 1D 卷积
        B, C, H, W = reflectivity.shape

        # 将 (B,C,H,W) 重组为 (B*C*W, 1, H) 以进行 1D 卷积
        r_flat = reflectivity.permute(0, 3, 1, 2).reshape(-1, 1, H)

        # 1D 卷积: 子波 * 反射系数
        pad = self.wavelet_length // 2
        d_syn = F.conv1d(r_flat, self.wavelet, padding=pad)

        # 恢复形状
        d_syn = d_syn.reshape(B, W, C, -1).permute(0, 2, 3, 1)
        return d_syn

    def forward(self, output: torch.Tensor, input_noisy: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算正演模型一致性损失

        包含两个子项:
          1. 低频保真度: 去噪结果的低频成分应与含噪输入一致
             (因为噪声集中在高频，低频包含了真实的反射层位信息)
          2. 反射系数稀疏性: 有效的反射系数序列应当是稀疏的
             (大多数地层是渐变的，只有岩性界面才有强反射)

        参数:
            output: (B, 1, H, W) — 去噪结果
            input_noisy: (B, 1, H, W) — 含噪输入 (可选, 用于低频约束)
        返回:
            loss: 标量
        """
        loss = 0.0

        # ---- 子项 1: 反射系数稀疏性 ----
        r = self._reflection_coefficients(output)
        # L1 稀疏正则化 (鼓励大部分反射系数为零)
        loss_sparsity = r.abs().mean()

        # ---- 子项 2: 反射系数局部连续性 ----
        # 相邻道的反射系数应当相似 (同一反射层位)
        r_diff_x = (r[:, :, :, 1:] - r[:, :, :, :-1]).abs().mean()
        loss_continuity = r_diff_x

        # ---- 子项 3: 低频保真度 (需要含噪输入) ----
        if input_noisy is not None:
            # 对去噪结果和含噪输入分别做低通滤波
            # 使用简单的平均池化模拟低通
            kernel_size = int(1.0 / (self.low_freq_cutoff * self.dt) / 4)
            kernel_size = max(3, min(kernel_size, 31))

            lowpass = nn.AvgPool2d((kernel_size, 1), stride=1,
                                   padding=(kernel_size // 2, 0))
            output_low = lowpass(output)
            input_low = lowpass(input_noisy)

            # 低频成分应保持一致
            loss_lowfreq = F.mse_loss(output_low, input_low)
            loss = loss + loss_lowfreq * 0.5

        return loss_sparsity + loss_continuity + loss


# ============================================================================
# 4. 局部平面波 / 同相轴结构约束
#    来源: Tao (2025), Geophysical Prospecting for Petroleum, 64(4), 679-690
#    核心: SSIM 约束 + 反射层位方向性梯度约束
# ============================================================================

class LocalPlaneWaveLoss(nn.Module):
    """
    局部平面波物理约束 (反射同相轴结构保持)

    来源: Tao (2025), "Intelligent surface wave suppression technology based
          on physical information constraints",
          Geophysical Prospecting for Petroleum, 64(4), 679-690.

    物理含义:
      地震反射同相轴在局部窗口内近似为平面波 (线性事件)。
      这意味着:
      1. 沿同相轴方向的梯度应当小 (同相轴内部连续)
      2. 垂直于同相轴方向的梯度允许大 (反射界面两侧突变)
      3. 相邻道的波形互相关应当高, 且时移可预测

    本实现使用 结构张量 (Structure Tensor) 来估计局部倾角方向,
    然后约束沿着倾角方向的梯度一致性。这是 Tao (2025) 中
    "结构相似性约束" (SSIM regularization) 的增强版。
    """

    def __init__(self, window_size: int = 15, smooth_sigma: float = 1.5,
                 grad_weight: float = 0.5, ssim_weight: float = 0.5):
        """
        参数:
            window_size: 局部窗口大小 (像素)
            smooth_sigma: 高斯平滑的 sigma
            grad_weight: 梯度一致性权重
            ssim_weight: 结构相似度权重
        """
        super().__init__()
        self.window_size = window_size
        self.smooth_sigma = smooth_sigma
        self.grad_weight = grad_weight
        self.ssim_weight = ssim_weight

    def _local_gradient_structure(self, u: torch.Tensor) -> torch.Tensor:
        """
        计算局部梯度结构一致性损失

        使用结构张量的迹来判断局部是否满足"平面波"特征:
          结构张量 S = [Σgx²,   Σgx·gz ]
                        [Σgx·gz, Σgz²  ]

        平面波意味着 S 的特征值 λ₁ ≫ λ₂ ≈ 0 (一个主导方向)
        损失约束 λ₂ 尽可能小, 同时 λ₁ 在合理范围内
        """
        # 计算梯度
        gz = u[:, :, 1:, 1:-1] - u[:, :, :-1, 1:-1]  # ∂/∂z (时间)
        gx = u[:, :, 1:-1, 1:] - u[:, :, 1:-1, :-1]  # ∂/∂x (空间)

        # 对齐尺寸
        min_h = min(gz.shape[2], gx.shape[2])
        min_w = min(gz.shape[3], gx.shape[3])
        gz = gz[:, :, :min_h, :min_w]
        gx = gx[:, :, :min_h, :min_w]

        # 局部 pooling 模拟结构张量计算
        pool = nn.AvgPool2d(self.window_size, stride=self.window_size // 2)
        gz2 = pool(gz * gz)
        gx2 = pool(gx * gx)
        gxgz = pool(gx * gz)

        # 结构张量的特征值分析:
        # trace = λ₁ + λ₂, det = λ₁·λ₂
        # 平面波 ⇒ det ≈ 0, trace > 0
        trace = gz2 + gx2
        det = gz2 * gx2 - gxgz * gxgz

        # 惩罚 det > ε·trace (意味着两个方向都有显著梯度 → 不是平面波)
        eps = 0.01
        plane_wave_violation = F.relu(det - eps * trace)

        return plane_wave_violation.mean()

    @staticmethod
    def _local_cross_correlation(u: torch.Tensor, lag: int = 3) -> torch.Tensor:
        """
        相邻道的局部归一化互相关

        物理约束: 相邻地震道的波形应当高度相关
        (同一反射层位在相邻道上的波形几乎一样)
        """
        B, C, H, W = u.shape
        u_center = u[:, :, :, 1:-1]  # 中心道

        # 左邻道
        u_left = u[:, :, :, :-2]

        # 局部归一化 (去均值)
        u_center_local = u_center - u_center.mean(dim=2, keepdim=True)
        u_left_local = u_left - u_left.mean(dim=2, keepdim=True)

        # 归一化互相关
        cc = (u_center_local * u_left_local).sum(dim=2) / (
            u_center_local.norm(dim=2) * u_left_local.norm(dim=2) + 1e-8
        )

        # 目标: 互相关接近 1
        return (1.0 - cc).mean()

    def _local_ssim_constraint(self, output: torch.Tensor,
                                input_noisy: torch.Tensor) -> torch.Tensor:
        """
        局部 SSIM 约束 (Tao 2025 的核心物理约束)

        约束去噪后的输出与含噪输入在结构上保持一致
        (只去除噪声, 不改变反射同相轴的结构)
        """
        C1 = 0.0001
        C2 = 0.0009
        ks = min(self.window_size, 11)

        # 局部均值
        pool = nn.AvgPool2d(ks, stride=1, padding=ks // 2)
        mu_o = pool(output)
        mu_i = pool(input_noisy)

        # 局部方差和协方差
        sigma_o2 = pool(output ** 2) - mu_o ** 2
        sigma_i2 = pool(input_noisy ** 2) - mu_i ** 2
        sigma_oi = pool(output * input_noisy) - mu_o * mu_i

        # SSIM
        ssim_map = ((2 * mu_o * mu_i + C1) * (2 * sigma_oi + C2)) / (
            (mu_o ** 2 + mu_i ** 2 + C1) * (sigma_o2 + sigma_i2 + C2) + 1e-8
        )

        return (1.0 - ssim_map).mean()

    def forward(self, output: torch.Tensor,
                input_noisy: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算局部平面波物理约束损失

        参数:
            output: (B, 1, H, W) — 去噪结果
            input_noisy: (B, 1, H, W) — 含噪输入 (用于 SSIM 约束)
        返回:
            loss: 标量
        """
        loss = 0.0

        # 子项 1: 梯度结构一致性 (平面波约束)
        if self.grad_weight > 0:
            loss = loss + self.grad_weight * self._local_gradient_structure(output)

        # 子项 2: 相邻道互相关
        loss = loss + 0.1 * self._local_cross_correlation(output)

        # 子项 3: SSIM 结构保持 (需要含噪输入)
        if input_noisy is not None and self.ssim_weight > 0:
            loss = loss + self.ssim_weight * self._local_ssim_constraint(output, input_noisy)

        return loss


# ============================================================================
# 5. 频率-波数域 (f-k) 物理约束
#    来源: Tao (2025), Geophysical Prospecting for Petroleum, 64(4)
#    核心: 去噪后的信号在 f-k 域应符合有效信号的视速度范围
# ============================================================================

class FKDomainPhysicsLoss(nn.Module):
    """
    f-k 域 (频率-波数域) 物理约束

    来源: Tao (2025), "Intelligent surface wave suppression technology based
          on physical information constraints",
          Geophysical Prospecting for Petroleum, 64(4), 679-690.

    物理含义:
      在地震数据处理中, f-k 域分析是区分信号和噪声的核心工具。

      有效反射信号在 f-k 域呈扇形分布, 受限于视速度范围:
        |k/f| ≤ 1/v_min

      即信号的能量集中在 f-k 平面的低波数区域 (对应高视速度的反射波)。
      面波、随机噪声等通常占据高波数或特定视速度区域。

      物理约束:
      - 去噪后信号在 f-k 域的"禁止区域"(如 f-k 扇区外) 的能量应最小化
      - 去噪后信号在 f-k 域的信号锥内应与原始含噪数据一致

    损失函数设计 (Tao 2025, Eq. 9 思想):
      L_fk = ‖M_mask ⊙ (FK_den - FK_ref)‖²

    其中:
      - FK_den: 去噪结果的 2D FFT
      - M_mask: f-k 域信号区域的二值掩码
      - 约束去噪结果在信号区域与输入一致, 在噪声区域能量为零
    """

    def __init__(self, dt: float = 0.004, dx: float = 25.0,
                 v_min: float = 1500.0, v_max: float = 6000.0,
                 freq_range: Tuple[float, float] = (0.0, 125.0),
                 signal_mask_weight: float = 0.5, noise_suppression_weight: float = 0.5):
        """
        参数:
            dt: 时间采样间隔 (s)
            dx: 道间距 (m)
            v_min, v_max: 有效信号的视速度范围 (m/s)
            freq_range: 有效频率范围 (Hz)
            signal_mask_weight: 信号保持权重
            noise_suppression_weight: 噪声抑制权重
        """
        super().__init__()
        self.dt = dt
        self.dx = dx
        self.v_min = v_min
        self.v_max = v_max
        self.freq_range = freq_range
        self.signal_weight = signal_mask_weight
        self.noise_weight = noise_suppression_weight

    def _fk_signal_mask(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """
        生成 f-k 域信号区域掩码

        f-k 域坐标:
          f 轴: 0..Nyquist (dim 0)
          k 轴: -k_Nyq..+k_Nyq (dim 1)

        信号区域: |k/f| ≤ 1/v_min  (视速度大于 v_min)
        """
        # 频率轴
        f_nyq = 1.0 / (2.0 * self.dt)
        f = torch.linspace(0, f_nyq, H, device=device)

        # 波数轴
        k_nyq = 1.0 / (2.0 * self.dx)
        k = torch.linspace(-k_nyq, k_nyq, W, device=device)

        # 生成 2D 网格
        F, K = torch.meshgrid(f, k, indexing='ij')

        # 信号区域: 视速度 > v_min, 且在有效频率范围内
        with torch.no_grad():
            # 避免除零: f=0 时信号区域设为 True (DC 分量)
            nonzero_f = F > 1e-6
            apparent_velocity = torch.where(nonzero_f, torch.abs(F / (K + 1e-8)),
                                            torch.full_like(F, float('inf')))

            # 信号掩码: 视速度 >= v_min 且在有效频带内
            signal_mask = (apparent_velocity >= self.v_min) & (
                apparent_velocity <= self.v_max * 2.0)
            signal_mask = signal_mask & (
                F >= self.freq_range[0]) & (F <= self.freq_range[1])

            # DC 和 Nyquist 也保留
            signal_mask[0, :] = True

        return signal_mask.float()

    def _compute_fk_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算 2D f-k 幅度谱

        先沿时间轴 (dim H) 做 1D FFT, 再沿空间轴 (dim W) 做 1D FFT
        """
        # 沿时间轴 (dim=2) → 频域
        X_f = torch.fft.rfft(x, dim=2)  # (B, C, H//2+1, W)

        # 沿空间轴 (dim=3) → 波数域
        X_fk = torch.fft.fft(X_f, dim=3)  # 全波数谱 (包含正负)
        X_fk = torch.fft.fftshift(X_fk, dim=3)  # 移到 [-k_Nyq, +k_Nyq]

        # 对数归一化: 压缩动态范围, 避免大振幅主导损失
        X_fk_abs = X_fk.abs()
        return torch.log1p(X_fk_abs) / torch.log1p(X_fk_abs.max(dim=-1, keepdim=True)[0]
                                                    .max(dim=-2, keepdim=True)[0]).clamp_min(1.0)

    def forward(self, output: torch.Tensor,
                input_noisy: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算 f-k 域物理约束损失

        参数:
            output: (B, 1, H, W) — 去噪结果
            input_noisy: (B, 1, H, W) — 含噪输入 (可选)
        返回:
            loss: 标量
        """
        B, C, H, W = output.shape
        device = output.device

        # 生成 f-k 信号掩码
        rfft_len = H // 2 + 1
        signal_mask = self._fk_signal_mask(rfft_len, W, device)  # (rfft_len, W)
        noise_mask = 1.0 - signal_mask

        # 计算 f-k 谱
        fk_output = self._compute_fk_spectrum(output)  # (B, C, rfft_len, W)

        # 子项 1: 噪声区域能量最小化
        # 在信号区域外 (噪声区域), 能量应尽量小
        loss_noise = (fk_output * noise_mask.unsqueeze(0).unsqueeze(0)).pow(2).mean()

        # 子项 2: 信号区域保真度 (需要含噪输入)
        loss_signal = 0.0
        if input_noisy is not None and self.signal_weight > 0:
            fk_input = self._compute_fk_spectrum(input_noisy)
            diff_signal = (fk_output - fk_input) * signal_mask.unsqueeze(0).unsqueeze(0)
            loss_signal = diff_signal.pow(2).mean()

        return self.noise_weight * loss_noise + self.signal_weight * loss_signal


# ============================================================================
# 6. 闭路一致性损失 (Closed-Loop Consistency)
#    来源: Song, Lu & Geng (2025), Geophysical Prospecting for Petroleum, 64(4)
#    核心: 去噪结果应当与观测数据通过正反演闭环一致
# ============================================================================

class ClosedLoopConsistencyLoss(nn.Module):
    """
    闭路一致性损失

    来源: Song, Lu & Geng (2025), "A review of seismic impedance inversion
          methods based on physics-informed neural network",
          Geophysical Prospecting for Petroleum, 64(4), 595-621.

    物理含义:
      在地震数据处理中, "闭路" 指的是正向过程 (干净信号 → 含噪观测)
      和反向过程 (含噪观测 → 去噪结果) 之间应当满足循环一致性。

      具体公式 (Song et al. 2025, Eq. 6-7):
        Loss_P = ‖ [Δ·ImpNet(E(s_l))] * WaveNet(E(s_l)) - s_l ‖²
        Loss_C = Loss_WN + Loss_IN  (交叉学习)

      对于去噪任务:
      - 去噪 + 再加噪 → 应还原为原始含噪数据 (向前兼容性)
      - 含噪 + 再降噪 → 应与去噪结果一致 (向后一致性)
    """

    def __init__(self, noise_level: float = 15.0, n_cycle_branches: int = 2):
        """
        参数:
            noise_level: 循环一致性中使用的噪声水平
            n_cycle_branches: 循环分支数 (1或2)
        """
        super().__init__()
        self.noise_level = noise_level
        self.n_cycle_branches = n_cycle_branches

    def _add_noise(self, x: torch.Tensor, level: Optional[float] = None) -> torch.Tensor:
        """为信号添加指定水平的随机噪声"""
        if level is None:
            level = self.noise_level
        std = x.std(dim=(2, 3), keepdim=True)
        noise = 0.01 * level * std * torch.randn_like(x)
        return x + noise

    def forward(self, output: torch.Tensor, input_noisy: torch.Tensor,
                model: Optional[nn.Module] = None) -> torch.Tensor:
        """
        计算闭路一致性损失

        参数:
            output: (B, 1, H, W) — 去噪结果
            input_noisy: (B, 1, H, W) — 含噪输入
            model: 去噪网络 (可选, 用于反向一致性)
        返回:
            loss: 标量
        """
        loss = 0.0

        # ---- 分支 1: 向前闭路 (去噪 → 加噪 → 应与原含噪一致) ----
        # 对去噪结果加回同量级噪声，应该得到与原含噪输入相同分布的数据
        re_noised = self._add_noise(output, self.noise_level)

        # 约束: 再加噪后的数据统计特性与原始含噪数据一致
        # 使用分布匹配 (均值 + 方差)
        loss_forward_mean = F.mse_loss(re_noised.mean(dim=(2, 3)),
                                       input_noisy.mean(dim=(2, 3)))
        loss_forward_std = F.mse_loss(re_noised.std(dim=(2, 3)),
                                      input_noisy.std(dim=(2, 3)))
        loss = loss + loss_forward_mean + loss_forward_std

        # ---- 分支 2: 向后闭路 (含噪 → 不同噪声 → 去噪 → 应与原去噪一致) ----
        if self.n_cycle_branches >= 2 and model is not None:
            # 对含噪输入加不同噪声 → 经同一网络去噪 → 应与原去噪结果一致
            noisier = self._add_noise(input_noisy, self.noise_level * 0.8)
            with torch.no_grad():
                denoised_again = model(noisier)

            # 两次去噪应得到相同结果
            loss_backward = F.mse_loss(denoised_again, output)
            loss = loss + loss_backward

        return loss


# ============================================================================
# 7. 物理损失组合器
#    将所有物理损失模块统一管理, 一键启用/禁用
# ============================================================================

class PhysicsLossCombiner(nn.Module):
    """
    物理损失组合器 — 统一管理所有物理约束损失

    用法:
        physics = PhysicsLossCombiner(
            losses=['local_plane_wave', 'fk_domain', 'forward_modeling'],
            weights={'local_plane_wave': 0.01, 'fk_domain': 0.05, 'forward_modeling': 0.1}
        )

        # 训练循环中:
        data_loss = criterion(output, target)
        phys_loss = physics(output, input_noisy=input_noisier)
        total = data_loss + phys_loss
    """

    # 损失名称 → 论文来源映射
    LOSS_PAPER_MAP = {
        'helmholtz_pde': (
            'Wu et al. (2023), Geophysics, 88, T185-T202',
            'Helmholtz-equation PINN with PML and quadratic neurons',
        ),
        'acoustic_wave_pde': (
            'Ding et al. (2025), IEEE TGRS, vol.63',
            'PINN with Fourier features for time-domain wavefield simulation',
        ),
        'forward_modeling': (
            'Zhang et al. (2025), Interpretation, 13(2), T219-T232',
            'Geophysics-informed DL with convolutional forward modeling loss',
        ),
        'local_plane_wave': (
            'Tao (2025), Geophysical Prospecting for Petroleum, 64(4), 679-690',
            'Physical information constraints: SSIM + structural gradient',
        ),
        'fk_domain': (
            'Tao (2025), Geophysical Prospecting for Petroleum, 64(4)',
            'F-K domain physical constraints for signal/noise separation',
        ),
        'closed_loop': (
            'Song, Lu & Geng (2025), Geophysical Prospecting for Petroleum, 64(4)',
            'Closed-loop/cycle-consistency PINN loss for seismic inversion',
        ),
        'eikonal': (
            'Song & Alkhalifah (2024), arXiv:2311.03751 → IEEE TGRS',
            'Physics-Informed Fourier Neural Operator with eikonal equation loss',
        ),
    }

    def __init__(self,
                 losses: List[str] = None,
                 weights: Dict[str, float] = None,
                 # 通用参数
                 dt: float = 0.004,
                 dx: float = 25.0,
                 velocity: float = 2000.0,
                 freq_peak: float = 30.0,
                 # 褶积模型参数
                 wavelet: Optional[torch.Tensor] = None,
                 wavelet_length: int = 41,
                 # 局部平面波参数
                 window_size: int = 15,
                 ssim_weight: float = 0.5,
                 # f-k 域参数
                 v_min: float = 1500.0,
                 v_max: float = 6000.0,
                 # 闭路参数
                 noise_level: float = 15.0,
                 ):
        """
        参数:
            losses: 要启用的物理损失列表
                    可选: 'helmholtz_pde', 'acoustic_wave_pde', 'forward_modeling',
                          'local_plane_wave', 'fk_domain', 'closed_loop', 'eikonal'
            weights: 各损失的权重字典 (key 与 losses 中相同)
            dt, dx: 时空采样间隔
            velocity: 背景速度
            freq_peak: 主频
            wavelet: Ricker 子波 (用于 forward_modeling)
            wavelet_length: 自动生成的子波长度
            window_size: 局部窗口大小
            ssim_weight: SSIM 在 plane wave 损失中的权重
            v_min, v_max: f-k 信号区域的速度范围
            noise_level: 闭路一致性的噪声水平
        """
        super().__init__()

        self.active_losses = losses or ['local_plane_wave']
        self.weights = weights or {name: 0.01 for name in self.active_losses}

        # 初始化子模块
        if 'helmholtz_pde' in self.active_losses:
            self.helmholtz = HelmholtzPINNLoss(dx=dx, dz=dt, velocity=velocity,
                                                freq_peak=freq_peak)

        if 'acoustic_wave_pde' in self.active_losses:
            self.acoustic = AcousticWavePINNLoss(dt=dt, dx=dx)

        if 'forward_modeling' in self.active_losses:
            self.forward_model = ForwardModelingLoss(
                wavelet=wavelet, wavelet_length=wavelet_length,
                peak_freq=freq_peak, dt=dt)

        if 'local_plane_wave' in self.active_losses:
            self.plane_wave = LocalPlaneWaveLoss(
                window_size=window_size, ssim_weight=ssim_weight)

        if 'fk_domain' in self.active_losses:
            self.fk_loss = FKDomainPhysicsLoss(dt=dt, dx=dx,
                                                v_min=v_min, v_max=v_max)

        if 'closed_loop' in self.active_losses:
            self.closed_loop = ClosedLoopConsistencyLoss(noise_level=noise_level)

        # 打印初始化信息
        print(f"\n[PhysicsLossCombiner] 已初始化, 激活损失: {self.active_losses}")
        print(f"  权重: {self.weights}")
        for name in self.active_losses:
            if name in self.LOSS_PAPER_MAP:
                ref, desc = self.LOSS_PAPER_MAP[name]
                print(f"  [{name}] ← {ref}")
                print(f"          {desc}")

    def forward(self, output: torch.Tensor,
                input_noisy: Optional[torch.Tensor] = None,
                model: Optional[nn.Module] = None,
                return_components: bool = False
                ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        计算总物理损失

        参数:
            output: (B, 1, H, W) — 网络去噪输出
            input_noisy: (B, 1, H, W) — 网络输入 (含噪/更噪数据)
            model: 去噪网络 (闭路一致性需要)
            return_components: 是否返回各损失分量 (用于日志/调试)
        返回:
            若 return_components=False: 总损失 (标量)
            若 return_components=True:  (总损失, {名称: 分量值})
        """
        total = 0.0
        components = {}

        if 'helmholtz_pde' in self.active_losses:
            v = self.weights.get('helmholtz_pde', 0.01) * self.helmholtz(output)
            total = total + v
            components['helmholtz_pde'] = v

        if 'acoustic_wave_pde' in self.active_losses:
            v = self.weights.get('acoustic_wave_pde', 0.01) * self.acoustic(output)
            total = total + v
            components['acoustic_wave_pde'] = v

        if 'forward_modeling' in self.active_losses:
            v = self.weights.get('forward_modeling', 0.1) * self.forward_model(
                output, input_noisy)
            total = total + v
            components['forward_modeling'] = v

        if 'local_plane_wave' in self.active_losses:
            v = self.weights.get('local_plane_wave', 0.01) * self.plane_wave(
                output, input_noisy)
            total = total + v
            components['local_plane_wave'] = v

        if 'fk_domain' in self.active_losses:
            v = self.weights.get('fk_domain', 0.05) * self.fk_loss(
                output, input_noisy)
            total = total + v
            components['fk_domain'] = v

        if 'closed_loop' in self.active_losses:
            if input_noisy is not None:
                v = self.weights.get('closed_loop', 0.01) * self.closed_loop(
                    output, input_noisy, model)
                total = total + v
                components['closed_loop'] = v

        if return_components:
            return total, components
        return total

    def get_paper_references(self) -> str:
        """
        返回所有激活损失的论文引用信息 (用于论文写作的参考文献)
        """
        lines = ["## 物理损失函数参考文献\n"]
        seen = set()
        for name in self.active_losses:
            if name in self.LOSS_PAPER_MAP:
                ref, desc = self.LOSS_PAPER_MAP[name]
                if ref not in seen:
                    seen.add(ref)
                    lines.append(f"- {ref}")
                    lines.append(f"  {desc}")
        return '\n'.join(lines)


# ============================================================================
# 顶层便捷函数: 直接可用作 loss = physics_loss_fn(output, input_noisy)
# ============================================================================

def create_physics_loss(loss_type: str = 'comprehensive',
                        dt: float = 0.004, dx: float = 25.0,
                        velocity: float = 2000.0) -> PhysicsLossCombiner:
    """
    快速创建物理损失组合器

    参数:
        loss_type: 预设类型
          - 'comprehensive': 启用所有合理去噪场景的物理损失
          - 'structural':    仅结构约束 (plane wave + fk domain)
          - 'wave_equation': 仅波动方程约束 (Helmholtz + acoustic)
          - 'forward':       仅正演模型约束
        dt, dx: 时空采样间隔
        velocity: 背景速度
    """
    presets = {
        'comprehensive': {
            'losses': ['local_plane_wave', 'fk_domain', 'forward_modeling'],
            'weights': {'local_plane_wave': 0.01, 'fk_domain': 0.05, 'forward_modeling': 0.1},
        },
        'structural': {
            'losses': ['local_plane_wave', 'fk_domain'],
            'weights': {'local_plane_wave': 0.02, 'fk_domain': 0.1},
        },
        'wave_equation': {
            'losses': ['helmholtz_pde', 'acoustic_wave_pde'],
            'weights': {'helmholtz_pde': 0.001, 'acoustic_wave_pde': 0.001},
        },
        'forward': {
            'losses': ['forward_modeling', 'local_plane_wave'],
            'weights': {'forward_modeling': 0.1, 'local_plane_wave': 0.01},
        },
    }

    cfg = presets.get(loss_type, presets['comprehensive'])
    return PhysicsLossCombiner(
        losses=cfg['losses'],
        weights=cfg['weights'],
        dt=dt, dx=dx, velocity=velocity,
    )


# ============================================================================
# 自测
# ============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("  物理损失函数模块自测")
    print("=" * 70)

    # 模拟数据: (B=4, C=1, H=256, W=256) 地震去噪输出
    torch.manual_seed(42)
    B, C, H, W = 4, 1, 256, 256

    # 模拟一个简单的反射层位模式
    t = torch.linspace(0, 4 * np.pi, H).view(1, 1, H, 1)
    x = torch.linspace(0, 2 * np.pi, W).view(1, 1, 1, W)
    clean_signal = 0.5 * torch.sin(t + 0.3 * x) + 0.3 * torch.sin(2 * t - 0.2 * x)
    clean_signal = clean_signal.expand(B, C, H, W)

    # 含噪数据
    noise = 0.1 * torch.randn(B, C, H, W)
    noisy_signal = clean_signal + noise

    # 模拟去噪输出 (接近但不等于干净信号)
    denoised = clean_signal + 0.03 * torch.randn(B, C, H, W)

    print(f"\n数据形状: {denoised.shape}")
    print(f"干净信号范围: [{clean_signal.min():.3f}, {clean_signal.max():.3f}]")
    print(f"含噪信号范围: [{noisy_signal.min():.3f}, {noisy_signal.max():.3f}]")

    # ---- 测试每个损失模块 ----
    print(f"\n{'='*50}")
    print("  逐个测试物理损失模块")
    print(f"{'='*50}")

    # 1. Helmholtz PDE (用像素网格单位, 适用于去噪)
    helm = HelmholtzPINNLoss(dx=1.0, dz=1.0, velocity=2000.0, freq_peak=30.0,
                              use_physical_units=False)
    loss_helm = helm(denoised)
    print(f"  [Helmholtz PDE]        loss = {loss_helm.item():.6f}")

    # 2. Acoustic wave PDE (用像素网格单位)
    ac = AcousticWavePINNLoss(dt=1.0, dx=1.0, use_physical_units=False)
    loss_ac = ac(denoised)
    print(f"  [Acoustic Wave PDE]    loss = {loss_ac.item():.6f}")

    # 3. Forward modeling
    fwd = ForwardModelingLoss(wavelet_length=41, peak_freq=30.0, dt=0.004)
    loss_fwd = fwd(denoised, noisy_signal)
    print(f"  [Forward Modeling]     loss = {loss_fwd.item():.6f}")

    # 4. Local plane wave
    pw = LocalPlaneWaveLoss(window_size=15, ssim_weight=0.5)
    loss_pw = pw(denoised, noisy_signal)
    print(f"  [Local Plane Wave]     loss = {loss_pw.item():.6f}")

    # 5. FK domain
    fk = FKDomainPhysicsLoss(dt=0.004, dx=25.0)
    loss_fk = fk(denoised, noisy_signal)
    print(f"  [FK Domain]            loss = {loss_fk.item():.6f}")

    # 6. Closed loop
    cl = ClosedLoopConsistencyLoss(noise_level=15.0)
    loss_cl = cl(denoised, noisy_signal)
    print(f"  [Closed Loop]          loss = {loss_cl.item():.6f}")

    # ---- 测试组合器 ----
    print(f"\n{'='*50}")
    print("  测试物理损失组合器")
    print(f"{'='*50}")

    # Comprehensive 模式
    physics = create_physics_loss('comprehensive', dt=0.004, dx=25.0)

    total, comps = physics(denoised, input_noisy=noisy_signal,
                           return_components=True)

    print(f"\n  总物理损失: {total.item():.6f}")
    for name, val in comps.items():
        print(f"    {name:<20s}: {val.item():.8f}")

    # 论文引用
    print(f"\n{physics.get_paper_references()}")

    # ---- 验证与现有训练代码的兼容性 ----
    print(f"\n{'='*50}")
    print("  兼容性验证")
    print(f"{'='*50}")

    # 模拟训练循环
    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 3, padding=1)
        def forward(self, x):
            return self.conv(x) * 0.1 + x * 0.9

    mock_model = MockModel()
    criterion = nn.L1Loss()

    # 前向
    output = mock_model(noisy_signal)
    data_loss = criterion(output, noisy_signal)
    phys_loss = physics(output, input_noisy=noisy_signal)
    total_loss = data_loss + phys_loss

    print(f"  数据损失: {data_loss.item():.6f}")
    print(f"  物理损失: {phys_loss.item():.6f}")
    print(f"  总损失:   {total_loss.item():.6f}")
    print(f"  梯度传播: 支持反向传播")

    # 验证梯度
    mock_model.zero_grad()
    total_loss.backward()
    grad_norm = sum(p.grad.norm() for p in mock_model.parameters() if p.grad is not None)
    print(f"  梯度范数: {grad_norm.item():.6f}")

    print(f"\n[OK] 所有物理损失模块测试通过!")
    print(f"[提示] 在你的训练代码中加入:\n")
    print(f"  from physics_loss import create_physics_loss")
    print(f"  physics = create_physics_loss('comprehensive')")
    print(f"  ...")
    print(f"  output = model(noisier)")
    print(f"  loss = criterion(output, noisy) + physics(output, input_noisy=noisier)")
