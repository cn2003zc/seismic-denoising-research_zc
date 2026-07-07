"""=== Core ===
Self-supervised losses for surface-wave attenuation.

中文说明：
这个文件是项目“领域化”的关键，不依赖干净标签也能约束模型：
1. mask consistency 负责自监督重建；
2. f-k 约束利用面波低视速度特征；
3. Hilbert 相位和局部梯度约束用于减少深层弱反射被误删。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F


EPS = 1e-8


def fk_mask(
    shape: Tuple[int, int],
    dt: float,
    dx: float,
    fmin: float,
    fmax: float,
    vmax: float,
    device: torch.device,
) -> torch.Tensor:
    """Build a low-apparent-velocity f-k mask for surface-wave energy."""
    n_time, n_trace = shape
    # freq 是时间频率轴，wnum 是空间波数轴；二者组合形成 f-k 域。
    freq = torch.fft.fftfreq(n_time, d=dt, device=device)
    wnum = torch.fft.fftfreq(n_trace, d=dx, device=device)
    f, k = torch.meshgrid(freq, wnum, indexing="ij")
    # 视速度 v_app = |f| / |k|。面波通常表现为低频、低视速度、横向连续强能量。
    # k=0 处用 eps 防止除零；这是数值安全要求，不改变主要物理含义。
    apparent_velocity = torch.abs(f) / torch.clamp(torch.abs(k), min=EPS)
    mask = (torch.abs(f) >= fmin) & (torch.abs(f) <= fmax) & (apparent_velocity <= vmax)
    return mask.float().view(1, 1, n_time, n_trace)


def analytic_signal(x: torch.Tensor) -> torch.Tensor:
    """Hilbert analytic signal along time axis.

    Input:
        x: float tensor [B, 1, T, N]
    Output:
        complex tensor [B, 1, T, N]
    """
    n_time = x.shape[-2]
    spectrum = torch.fft.fft(x, dim=-2)
    h = torch.zeros(n_time, device=x.device, dtype=x.dtype)
    # Hilbert 解析信号：保留正频率、抑制负频率，从而得到瞬时相位。
    # 这里沿时间轴做 Hilbert，因为相位保护针对每一道地震波形。
    if n_time % 2 == 0:
        h[0] = 1.0
        h[n_time // 2] = 1.0
        h[1 : n_time // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n_time + 1) // 2] = 2.0
    return torch.fft.ifft(spectrum * h.view(1, 1, n_time, 1), dim=-2)


def gradient_structure_loss(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Reflection structure preservation using local gradients. Needs no GT."""
    # 时间梯度约束波形局部变化，横向梯度约束同相轴连续性；二者都不需要干净标签。
    dt_a = a[..., 1:, :] - a[..., :-1, :]
    dt_b = b[..., 1:, :] - b[..., :-1, :]
    dx_a = a[..., :, 1:] - a[..., :, :-1]
    dx_b = b[..., :, 1:] - b[..., :, :-1]
    wt = weight[..., 1:, :]
    wx = weight[..., :, 1:]
    # 用权重归一化而不是直接 mean，避免深层加权后 loss 尺度随 patch 大小变化太大。
    loss_t = (torch.abs(dt_a - dt_b) * wt).sum() / torch.clamp(wt.sum(), min=EPS)
    loss_x = (torch.abs(dx_a - dx_b) * wx).sum() / torch.clamp(wx.sum(), min=EPS)
    return loss_t + loss_x


@dataclass
class SelfSupervisedLossConfig:
    # dt/dx 必须和数据真实采样一致，否则 f-k mask 的视速度范围会失真。
    dt: float = 0.004
    dx: float = 10.0
    fmin: float = 2.0
    fmax: float = 18.0
    vmax: float = 900.0
    # deep_start_frac 之后逐渐提高权重，对应“深层弱信号更容易被面波去除网络误伤”的实验假设。
    deep_start_frac: float = 0.45
    deep_weight: float = 2.0
    lambda_mask: float = 1.0
    lambda_fk_suppress: float = 0.15
    lambda_fk_preserve: float = 0.10
    lambda_phase: float = 0.05
    lambda_structure: float = 0.05
    lambda_residual_guard: float = 0.05


class SelfSupervisedSurfaceWaveLoss(nn.Module):
    """Self-supervised objective. It does not require ground truth.

    Inputs:
        outputs["clean"]: float tensor [B, 1, T, N]
        outputs["residual"]: float tensor [B, 1, T, N]
        observed: float tensor [B, 1, T, N]
        mask: float tensor [B, 1, T, N]

    Output:
        total_loss: scalar tensor
        logs: dict of detached scalar tensors

    Physical assumptions:
        1. Ground roll is concentrated in a low-apparent-velocity f-k region.
        2. Outside that f-k region, the output should preserve input reflection energy.
        3. Late-time phase/structure changes should be penalized to protect weak deep signals.
    """

    def __init__(self, config: SelfSupervisedLossConfig) -> None:
        super().__init__()
        self.cfg = config

    def _deep_weight(self, observed: torch.Tensor) -> torch.Tensor:
        n_time = observed.shape[-2]
        t = torch.linspace(0.0, 1.0, n_time, device=observed.device, dtype=observed.dtype)
        # sigmoid 平滑加权，避免在某个时间采样点突然改变 loss 权重造成训练不稳定。
        weight = 1.0 + self.cfg.deep_weight * torch.sigmoid((t - self.cfg.deep_start_frac) * 20.0)
        return weight.view(1, 1, n_time, 1)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        observed: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        clean = outputs["clean"]
        residual = outputs["residual"]
        deep_w = self._deep_weight(observed)

        # 自监督 mask loss：只在被遮挡位置要求 clean 回到 observed，避免网络简单复制全部输入。
        mask_weight = mask * deep_w
        mask_loss = (torch.abs(clean - observed) * mask_weight).sum() / torch.clamp(mask_weight.sum(), min=EPS)

        # f-k mask 固定由采样参数和物理阈值决定，不从数据中学习，便于解释和复现。
        fk = fk_mask(
            clean.shape[-2:],
            self.cfg.dt,
            self.cfg.dx,
            self.cfg.fmin,
            self.cfg.fmax,
            self.cfg.vmax,
            clean.device,
        )
        clean_fft = torch.fft.fft2(clean, dim=(-2, -1))
        obs_fft = torch.fft.fft2(observed, dim=(-2, -1))
        res_fft = torch.fft.fft2(residual, dim=(-2, -1))
        # 频域 loss 使用 abs 幅度，避免直接比较复数实部/虚部带来的相位缠绕问题。
        clean_abs = torch.abs(clean_fft)
        obs_diff_abs = torch.abs(clean_fft - obs_fft)
        res_abs = torch.abs(res_fft)

        # clean 在面波 f-k 区域内应被压低，这是“去面波”的主要约束。
        fk_suppress = (clean_abs * fk).mean()
        # 非面波区域不应被大幅改动，用来保护反射能量。
        fk_preserve = (obs_diff_abs * (1.0 - fk)).mean()
        # residual 只应主要落在面波区域；如果 residual 在非面波区能量很大，说明模型可能误删有效波。
        residual_guard = (res_abs * (1.0 - fk)).mean()

        z_clean = analytic_signal(clean)
        z_obs = analytic_signal(observed)
        phase_diff = torch.angle(z_clean) - torch.angle(z_obs)
        # 振幅太小处相位本身不稳定，所以用观测解析信号振幅作为相位约束权重，并做上限裁剪。
        amp_weight = torch.abs(z_obs) / torch.clamp(torch.abs(z_obs).mean(dim=-2, keepdim=True), min=EPS)
        phase_weight = deep_w * amp_weight.clamp(0.0, 5.0)
        # 1-cos(delta_phase) 避免 2pi 周期跳变带来的相位差不连续。
        phase_loss = ((1.0 - torch.cos(phase_diff)) * phase_weight).mean()

        # 结构连续性约束只要求局部梯度接近，不强迫振幅完全一致，因此比直接 L1 更适合保护弱反射形态。
        structure_loss = gradient_structure_loss(clean, observed, deep_w.expand_as(observed))

        total = (
            self.cfg.lambda_mask * mask_loss
            + self.cfg.lambda_fk_suppress * fk_suppress
            + self.cfg.lambda_fk_preserve * fk_preserve
            + self.cfg.lambda_phase * phase_loss
            + self.cfg.lambda_structure * structure_loss
            + self.cfg.lambda_residual_guard * residual_guard
        )
        logs = {
            "loss": total.detach(),
            "mask": mask_loss.detach(),
            "fk_suppress": fk_suppress.detach(),
            "fk_preserve": fk_preserve.detach(),
            "phase": phase_loss.detach(),
            "structure": structure_loss.detach(),
            "residual_guard": residual_guard.detach(),
        }
        return total, logs


@dataclass
class SupervisedLossConfig:
    lambda_l1: float = 1.0
    lambda_spectrum: float = 0.05
    lambda_phase: float = 0.05
    lambda_structure: float = 0.05


class SupervisedDenoisingLoss(nn.Module):
    """Supervised loss for synthetic data. It requires ground truth.

    Inputs:
        outputs["clean"]: float tensor [B, 1, T, N]
        target: float tensor [B, 1, T, N]
        observed: optional noisy input [B, 1, T, N]

    Output:
        total_loss: scalar tensor
        logs: dict of detached scalar tensors
    """

    def __init__(self, config: SupervisedLossConfig) -> None:
        super().__init__()
        self.cfg = config

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor,
        observed: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        clean = outputs["clean"]
        # 合成实验有 clean 标签，所以主项使用 L1；L1 比 L2 对局部强噪声更稳健。
        l1 = F.l1_loss(clean, target)
        # 频谱项要求整体频率/波数分布接近 clean，避免只优化时域误差但频带异常。
        spectrum = torch.abs(torch.fft.fft2(clean, dim=(-2, -1)) - torch.fft.fft2(target, dim=(-2, -1))).mean()

        z_clean = analytic_signal(clean)
        z_target = analytic_signal(target)
        # 合成标签可用时，相位约束直接对齐 target，用于检查自监督相位项是否有意义。
        phase = (1.0 - torch.cos(torch.angle(z_clean) - torch.angle(z_target))).mean()

        weight = torch.ones_like(target)
        # 监督结构项不做深层加权，保持合成上界实验尽量中性。
        structure = gradient_structure_loss(clean, target, weight)
        total = (
            self.cfg.lambda_l1 * l1
            + self.cfg.lambda_spectrum * spectrum
            + self.cfg.lambda_phase * phase
            + self.cfg.lambda_structure * structure
        )
        logs = {
            "loss": total.detach(),
            "l1": l1.detach(),
            "spectrum": spectrum.detach(),
            "phase": phase.detach(),
            "structure": structure.detach(),
        }
        return total, logs
