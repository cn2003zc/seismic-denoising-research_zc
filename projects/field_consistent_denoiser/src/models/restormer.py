"""
Restormer baseline for Phase 3 validation experiment.

Based on: Zamir et al., "Restormer: Efficient Transformer for
High-Resolution Image Restoration", CVPR 2022.

Adapted for variable input channels (1, 2, or 3) to support
multi-attribute input (Amplitude, Amplitude+FK, Amplitude+Dip,
Amplitude+FK+Dip).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================================================================
# Core Restormer building blocks
# ===================================================================

class MDTA(nn.Module):
    """Multi-Dconv head Transposed Attention (channel-wise)."""
    def __init__(self, channels: int, num_heads: int = 4, bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            channels * 3, channels * 3,
            kernel_size=3, stride=1, padding=1,
            groups=channels * 3, bias=bias,
        )
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(b, self.num_heads, -1, h * w)
        k = k.reshape(b, self.num_heads, -1, h * w)
        v = v.reshape(b, self.num_heads, -1, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, -1, h, w)
        return self.project_out(out)


class GDFN(nn.Module):
    """Gated-Dconv Feed-Forward Network."""
    def __init__(self, channels: int, expansion_factor: float = 2.66, bias: bool = False):
        super().__init__()
        hidden = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden * 2, hidden * 2,
            kernel_size=3, stride=1, padding=1,
            groups=hidden * 2, bias=bias,
        )
        self.project_out = nn.Conv2d(hidden, channels, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        return self.project_out(x)


class TransformerBlock(nn.Module):
    """Restormer Transformer block with channel-wise LayerNorm.

    Uses ``permute → LayerNorm(channels) → permute back`` to normalize
    over the channel dimension, following the original Restormer design.

    Supports gradient checkpointing during training to reduce GPU memory.
    """

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = MDTA(channels, num_heads)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = GDFN(channels)

    def _attn_block(self, x):
        return self.attn(self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))

    def _ffn_block(self, x):
        return self.ffn(self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))

    def forward(self, x):
        if self.training and x.requires_grad:
            from torch.utils.checkpoint import checkpoint
            x = x + checkpoint(self._attn_block, x, use_reentrant=False)
            x = x + checkpoint(self._ffn_block, x, use_reentrant=False)
        else:
            x = x + self._attn_block(x)
            x = x + self._ffn_block(x)
        return x


# ===================================================================
# Restormer (encoder-decoder)
# ===================================================================

class Restormer(nn.Module):
    """
    Restormer denoising network with configurable input channels.

    Parameters
    ----------
    in_channels : int
        1 = amplitude only
        2 = amplitude + FK (or amplitude + Dip)
        3 = amplitude + FK + Dip
    out_channels : int
        Output channels (1 = denoised amplitude).
    dim : int
        Base feature dimension.
    num_blocks : list[int]
        Number of Transformer blocks at each encoder level.
    num_refinement : int
        Number of refinement blocks at the bottleneck.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        dim: int = 48,
        num_blocks: tuple = (4, 6, 6, 8),
        num_heads: tuple = (1, 2, 4, 8),
        num_refinement: int = 4,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # ---- Input projection ---------------------------------------------
        self.input_proj = nn.Conv2d(in_channels, dim, kernel_size=3, padding=1)

        # ---- Encoder ------------------------------------------------------
        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim, num_heads[0]) for _ in range(num_blocks[0])
        ])
        self.down1 = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2)

        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim * 2, num_heads[1]) for _ in range(num_blocks[1])
        ])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, kernel_size=2, stride=2)

        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(dim * 4, num_heads[2]) for _ in range(num_blocks[2])
        ])
        self.down3 = nn.Conv2d(dim * 4, dim * 8, kernel_size=2, stride=2)

        # ---- Bottleneck ---------------------------------------------------
        self.bottleneck = nn.Sequential(*[
            TransformerBlock(dim * 8, num_heads[3]) for _ in range(num_blocks[3])
        ])

        # ---- Refinement ---------------------------------------------------
        self.refinement = nn.Sequential(*[
            TransformerBlock(dim * 8, num_heads[3]) for _ in range(num_refinement)
        ])

        # ---- Decoder ------------------------------------------------------
        self.up1 = nn.ConvTranspose2d(dim * 8, dim * 4, kernel_size=2, stride=2)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim * 4, num_heads[2]) for _ in range(num_blocks[2])
        ])

        self.up2 = nn.ConvTranspose2d(dim * 4, dim * 2, kernel_size=2, stride=2)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim * 2, num_heads[1]) for _ in range(num_blocks[1])
        ])

        self.up3 = nn.ConvTranspose2d(dim * 2, dim, kernel_size=2, stride=2)
        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim, num_heads[0]) for _ in range(num_blocks[0])
        ])

        # ---- Output projection --------------------------------------------
        self.output_proj = nn.Conv2d(dim, out_channels, kernel_size=3, padding=1)

        # Weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # Input
        x = self.input_proj(x)

        # Encoder
        enc1 = self.encoder_level1(x)
        x = self.down1(enc1)

        enc2 = self.encoder_level2(x)
        x = self.down2(enc2)

        enc3 = self.encoder_level3(x)
        x = self.down3(enc3)

        # Bottleneck + Refinement
        x = self.bottleneck(x)
        x = self.refinement(x)

        # Decoder with skip connections
        x = self.up1(x) + enc3
        x = self.decoder_level3(x)

        x = self.up2(x) + enc2
        x = self.decoder_level2(x)

        x = self.up3(x) + enc1
        x = self.decoder_level1(x)

        # Output
        return self.output_proj(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ===================================================================
# Factory
# ===================================================================

def create_restormer(in_channels: int, out_channels: int = 1, dim: int = 48) -> Restormer:
    """Create a Restormer with given input channels."""
    return Restormer(in_channels=in_channels, out_channels=out_channels, dim=dim)
