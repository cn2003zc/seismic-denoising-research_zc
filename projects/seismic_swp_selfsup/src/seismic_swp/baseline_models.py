"""=== Core ===
Model variants for controlled ablations.

中文说明：
这个文件只服务消融实验，不引入新创新点。
full / no_haar / no_ssm / plain_resunet 四个变体一次只改变一个核心因素，
用于判断小波分解和方向扫描到底有没有贡献。
"""

from __future__ import annotations

import torch
from torch import nn

from .model import ConvBlock, HaarWaveletDown, SeismicDirectionalMambaBlock, SurfaceWaveRemovalNet


class StrideConvDown(nn.Module):
    """Ordinary stride-2 convolution used to ablate Haar downsampling."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        # 用普通 stride=2 卷积替代 Haar，下采样能力保留，但去掉显式多频带先验。
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=1, num_channels=out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvContextBlock(nn.Module):
    """Small convolutional context block used to ablate directional SSM."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        # 用局部卷积块替代方向 SSM，参数和表达能力仍存在，但不再显式建模长程道集依赖。
        self.net = ConvBlock(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AblationSurfaceWaveNet(nn.Module):
    """ResUNet-lite variant with switchable Haar and directional SSM.

    Input:
        x: float tensor [B, 2, T, N]
    Output:
        dict with clean/residual tensors [B, 1, T, N]
    """

    def __init__(
        self,
        in_ch: int = 2,
        base_ch: int = 24,
        use_haar: bool = True,
        use_ssm: bool = True,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        # use_haar 控制是否使用小波下采样；use_ssm 控制是否使用时间/横向双方向扫描。
        down = HaarWaveletDown if use_haar else StrideConvDown
        context = (
            (lambda ch: SeismicDirectionalMambaBlock(ch, use_checkpoint=use_checkpoint))
            if use_ssm
            else ConvContextBlock
        )
        self.stem = ConvBlock(in_ch, base_ch)
        self.down1 = down(base_ch, base_ch * 2)
        self.ssm1 = context(base_ch * 2)
        self.down2 = down(base_ch * 2, base_ch * 4)
        self.bottleneck = context(base_ch * 4)
        self.up1 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=3, padding=1)
        self.apply(SurfaceWaveRemovalNet._init_weights)

    @staticmethod
    def _match_size(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        # 与主模型一致，处理奇偶尺寸导致的上采样边界差异。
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
        # 和主模型保持同样的残差预测形式，保证消融比较只改变模块，不改变输出定义。
        clean = x_obs - residual
        return {"clean": clean, "residual": residual}


def build_model(
    variant: str,
    in_ch: int = 2,
    base_ch: int = 24,
    use_checkpoint: bool = False,
) -> nn.Module:
    """Build a model variant for fair ablations."""
    # full: Haar + 方向 SSM，完整方案。
    if variant == "full":
        return SurfaceWaveRemovalNet(in_ch=in_ch, base_ch=base_ch, use_checkpoint=use_checkpoint)
    # no_haar: 只去掉小波分解，验证多频带下采样是否有效。
    if variant == "no_haar":
        return AblationSurfaceWaveNet(in_ch=in_ch, base_ch=base_ch, use_haar=False, use_ssm=True, use_checkpoint=use_checkpoint)
    # no_ssm: 只去掉方向扫描，验证长程时间/横向依赖建模是否有效。
    if variant == "no_ssm":
        return AblationSurfaceWaveNet(in_ch=in_ch, base_ch=base_ch, use_haar=True, use_ssm=False, use_checkpoint=use_checkpoint)
    # plain_resunet: 两个领域化模块都去掉，作为最朴素 ResUNet 对照。
    if variant == "plain_resunet":
        return AblationSurfaceWaveNet(in_ch=in_ch, base_ch=base_ch, use_haar=False, use_ssm=False, use_checkpoint=use_checkpoint)
    raise ValueError(f"Unknown model variant: {variant}")
