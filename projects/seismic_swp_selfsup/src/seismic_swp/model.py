"""=== Core ===
Minimal model for self-supervised surface-wave attenuation.

中文说明：
这个文件只定义当前项目的最小可行模型，不额外加入 Restormer、Swin 等未验证模块。
网络目标不是“追求复杂”，而是围绕两个地震数据痛点做领域化改造：
1. 面波在低频、低视速度区域更强，所以用 Haar 分解显式保留多频带信息；
2. 地震道集同时存在时间轴连续性和横向同相轴连续性，所以用双方向扫描建模长程依赖。
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _valid_group_count(channels: int, max_groups: int = 8) -> int:
    # GroupNorm 要求通道数能被 group 数整除；这里自动选择合法 group，避免小模型通道数变化时报错。
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        # 采用普通 3x3 卷积块作为 U-Net 基础单元，保证 baseline 足够朴素，便于消融解释。
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_valid_group_count(out_ch), num_channels=out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_valid_group_count(out_ch), num_channels=out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HaarWaveletDown(nn.Module):
    """Haar wavelet downsampling with a residual path.

    Input:
        x: float tensor [B, C, T, N]
    Output:
        y: float tensor [B, out_ch, ceil(T/2), ceil(N/2)]
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        # Haar 的低通/高通滤波器固定，不参与训练；这样“多频带分解”来自明确数学操作，而不是黑盒卷积。
        lo = torch.tensor([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)])
        hi = torch.tensor([1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)])
        filters = torch.stack(
            [
                torch.outer(lo, lo),
                torch.outer(lo, hi),
                torch.outer(hi, lo),
                torch.outer(hi, hi),
            ],
            dim=0,
        )
        self.register_buffer("filters", filters[:, None, :, :])
        self.wavelet_proj = nn.Conv2d(in_ch * 4, out_ch, kernel_size=1, bias=False)
        self.residual = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=_valid_group_count(out_ch), num_channels=out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 如果 T 或 N 是奇数，补 1 个采样点，保证 stride=2 的 Haar 分解不会丢掉边缘。
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2))
        b, c, _, _ = x.shape
        # 对每个输入通道独立做 LL/LH/HL/HH 分解，避免不同特征通道在分解阶段互相污染。
        filters = self.filters.repeat(c, 1, 1, 1)
        coeff = F.conv2d(x, filters, stride=2, groups=c)
        coeff = coeff.view(b, c * 4, coeff.shape[-2], coeff.shape[-1])
        # 小波分支负责显式时频分解；残差下采样分支保留原始振幅线索，降低固定 Haar 过强先验带来的损伤。
        y = self.wavelet_proj(coeff) + self.residual(x)
        return self.act(self.norm(y))


class BiDirectionalSSM1D(nn.Module):
    """A safe, dependency-free bidirectional SSM block inspired by Mamba scans.

    Input:
        x: float tensor [B, L, C]
    Output:
        y: float tensor [B, L, C]
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        # value 用于状态扫描，gate 控制每个位置输出强度，形式上接近 Mamba 的选择性门控思想。
        self.in_proj = nn.Linear(channels, channels * 2)
        # 深度可分离 1D 卷积提供短程局部上下文，扫描递推再补长程依赖。
        self.dwconv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.logit_decay = nn.Parameter(torch.zeros(channels))
        self.skip = nn.Parameter(torch.ones(channels))
        self.out_proj = nn.Linear(channels, channels)

    def _scan(self, value: torch.Tensor) -> torch.Tensor:
        # decay 控制历史状态保留比例。sigmoid 限制在 (0,1)，避免递推状态数值发散。
        decay = torch.sigmoid(self.logit_decay).view(1, -1)
        state = torch.zeros(value.shape[0], value.shape[2], device=value.device, dtype=value.dtype)
        outs = []
        one_minus_decay = 1.0 - decay
        # 这里是依赖最少的 SSM/Mamba-like 扫描实现，牺牲一点速度，换来代码可读、可复现、无外部 CUDA 扩展依赖。
        for t in range(value.shape[1]):
            state = decay * state + one_minus_decay * value[:, t, :]
            outs.append(state)
        return torch.stack(outs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        value, gate = self.in_proj(x).chunk(2, dim=-1)
        value = self.dwconv(value.transpose(1, 2)).transpose(1, 2)
        # 双向扫描同时利用过去和未来上下文；用于离线地震处理是合理的，但不能用于严格实时预测场景。
        y_forward = self._scan(value)
        y_backward = self._scan(torch.flip(value, dims=[1]))
        y_backward = torch.flip(y_backward, dims=[1])
        # skip 项让模块退化到局部特征映射也能工作，防止递推扫描在训练早期破坏弱反射。
        y = (y_forward + y_backward + self.skip.view(1, 1, -1) * value) * F.silu(gate)
        return residual + self.out_proj(y)


class SeismicDirectionalMambaBlock(nn.Module):
    """Time-axis and receiver-axis bidirectional SSM scans.

    Input:
        x: float tensor [B, C, T, N]
    Output:
        y: float tensor [B, C, T, N]
    """

    def __init__(self, channels: int, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.time_scan = BiDirectionalSSM1D(channels)
        self.trace_scan = BiDirectionalSSM1D(channels)
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        self.use_checkpoint = use_checkpoint

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, n = x.shape
        # 时间轴扫描：把每一道 trace 当成长度为 T 的序列，建模波形随时间的长程相关。
        time_in = x.permute(0, 3, 2, 1).reshape(b * n, t, c)
        time_out = self.time_scan(time_in).reshape(b, n, t, c).permute(0, 3, 2, 1)

        # 横向道集扫描：把同一时间采样下的 N 道看成序列，建模同相轴/面波的横向连续性。
        trace_in = x.permute(0, 2, 3, 1).reshape(b * t, n, c)
        trace_out = self.trace_scan(trace_in).reshape(b, t, n, c).permute(0, 3, 1, 2)

        # 用 1x1 卷积融合两个方向的信息，并保留外层残差，避免方向扫描成为过强约束。
        return x + self.fuse(torch.cat([time_out, trace_out], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # checkpoint 只在训练时启用，用计算换显存；验证/预测保持直接前向，便于稳定复现。
        if self.training and self.use_checkpoint:
            return checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class SurfaceWaveRemovalNet(nn.Module):
    """ResUNet-lite with Haar downsampling and directional SSM bottlenecks.

    Input:
        x: float tensor [B, 2, T, N].
           channel 0 is masked observed gather, channel 1 is mask.
    Output:
        dict with:
            clean: float tensor [B, 1, T, N], estimated reflection-preserving output.
            residual: float tensor [B, 1, T, N], estimated removed surface-wave component.
    """

    def __init__(self, in_ch: int = 2, base_ch: int = 24, use_checkpoint: bool = False) -> None:
        super().__init__()
        # 输入第 0 通道是带 mask 的观测数据，第 1 通道是二值 mask；这样自监督训练知道哪些位置被遮挡。
        self.stem = ConvBlock(in_ch, base_ch)
        # 编码端用 Haar 下采样，目的是让低频面波和较高频反射在特征层更容易被分开处理。
        self.down1 = HaarWaveletDown(base_ch, base_ch * 2)
        self.ssm1 = SeismicDirectionalMambaBlock(base_ch * 2, use_checkpoint=use_checkpoint)
        self.down2 = HaarWaveletDown(base_ch * 2, base_ch * 4)
        self.bottleneck = SeismicDirectionalMambaBlock(base_ch * 4, use_checkpoint=use_checkpoint)
        self.up1 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=3, padding=1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # 显式初始化，避免不同 PyTorch 默认初始化版本造成实验不可追溯。
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _match_size(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        # Haar 下采样前可能补边；上采样后裁回 skip connection 的尺寸，保证拼接不因奇偶尺寸失败。
        return x[..., : ref.shape[-2], : ref.shape[-1]]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_obs = x[:, :1]
        e1 = self.stem(x)
        e2 = self.ssm1(self.down1(e1))
        b = self.bottleneck(self.down2(e2))
        d1 = self._match_size(self.up1(b), e2)
        d1 = self.dec1(torch.cat([d1, e2], dim=1))
        d2 = self._match_size(self.up2(d1), e1)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))
        residual = self.head(d2)
        # 网络预测“要去掉的面波/噪声残差”，再用 observed - residual 得到 clean。
        # 这种残差形式比直接预测 clean 更保守，适合“保护深层弱信号”的任务叙事。
        clean = x_obs - residual
        return {"clean": clean, "residual": residual}
