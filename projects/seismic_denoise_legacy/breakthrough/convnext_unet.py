"""
================================================================================
 ConvNeXt U-Net — 现代大核卷积替代 3x3 卷积

 与 model.py SeismicModifiedUNet 严格对应:
   5 层 encoder-decoder, 通道 48→96→144→192→240
   raw_input skip (Cheng 2024 design)
   nearest upsample + conv decoder

 唯一区别: 每层的 3x3 Conv+LeakyReLU 换成 ConvNeXt Block
   (depthwise 7x7 conv + GELU + pointwise expansion)

 引用: Liu et al. (2022) "A ConvNet for the 2020s", CVPR
================================================================================
"""

import torch
import torch.nn as nn


class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt Block: depthwise conv 7x7 + GELU + pointwise expand/contract

    和标准 ConvNeXt 的区别:
      - 没有 LayerNorm (地震数据振幅动态范围大, Cheng 2024 不用 BN)
      - 用 GELU 替代 LeakyReLU (ConvNeXt 标准)
      - dropout_rate=0 (小数据集不用 dropout)
    """

    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)  # ConvNeXt 标准用 LN, 比 BN 更适合小 batch
        self.pw_expand = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pw_contract = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        shortcut = x
        B, C, H, W = x.shape

        # depthwise 7x7
        x = self.dwconv(x)

        # permute for LayerNorm + MLP (ConvNeXt 标准设计)
        x = x.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
        x = self.norm(x)
        x = self.pw_expand(x)
        x = self.act(x)
        x = self.pw_contract(x)
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]

        x = self.drop_path(x)
        return x + shortcut


class DropPath(nn.Module):
    """Stochastic depth (drop paths) for regularizing deep networks."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return x * random_tensor / keep_prob


class ConvNeXtUNet(nn.Module):
    """
    ConvNeXt U-Net — 5 层, 通道与 model.py 严格对应

    结构:
      enc1: 1→48   ConvNeXtBlock×2  [256×256]
      enc2: 48→96  ConvNeXtBlock×2  [128×128]
      enc3: 96→144 ConvNeXtBlock×2  [64×64]
      enc4: 144→192 ConvNeXtBlock×2 [32×32]
      enc5: 192→240 ConvNeXtBlock×2 [16×16]
      bottleneck: 240              [8×8]
      dec5→dec1: upsample + skip concat + ConvNeXtBlock×2 + channel reduce
      final: concat raw_input → 1ch output
    """

    def __init__(self, depths=(2, 2, 2, 2, 2),
                 channels=(48, 96, 144, 192, 240),
                 drop_path_rate=0.1):
        super().__init__()
        self.channels = channels

        # ---- Encoder ----
        # Stem: 1ch → 48ch (用 4x4 stride=4 conv? 不, 保持 3x3 匹配 CNN)
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size=3, padding=1),
            nn.GELU(),
        )

        # Patch merging (downsample)
        self.downsample = nn.ModuleList()
        for i in range(len(channels)):
            if i > 0:
                self.downsample.append(nn.Sequential(
                    nn.Conv2d(channels[i - 1], channels[i], kernel_size=2, stride=2),
                    nn.GELU(),
                ))

        # Encoder ConvNeXt blocks
        self.enc_blocks = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i, (depth, ch) in enumerate(zip(depths, channels)):
            blocks = nn.ModuleList()
            for j in range(depth):
                blocks.append(ConvNeXtBlock(ch, drop_path=dp_rates[cur]))
                cur += 1
            self.enc_blocks.append(blocks)

        # Deep pool: 16→8
        self.deep_pool = nn.Conv2d(channels[-1], channels[-1], kernel_size=2, stride=2)

        # Bottleneck (与 CNN U-Net 一致: Conv + GELU)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(channels[-1], channels[-1], kernel_size=3, padding=1),
            nn.GELU(),
        )

        # ---- Decoder ----
        self.upsample = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.dec_reduce = nn.ModuleList()

        for i in range(len(channels)):
            # 从深到浅: i=0 对应最深层
            ch = channels[len(channels) - 1 - i]
            prev_ch = channels[-1] if i == 0 else channels[len(channels) - i]
            skip_ch = ch

            self.upsample.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(prev_ch, ch, kernel_size=1),  # pointwise match skip
                nn.GELU(),
            ))

            # Decoder blocks: input = cat(up, skip) = 2*ch
            blocks = nn.ModuleList()
            for j in range(depths[len(channels) - 1 - i]):
                blocks.append(ConvNeXtBlock(ch * 2, drop_path=0.0))
            self.dec_blocks.append(blocks)

            # Channel reduce: 2*ch → ch
            self.dec_reduce.append(nn.Sequential(
                nn.Conv2d(ch * 2, ch, kernel_size=1),
                nn.GELU(),
            ))

        # Final fuse + output (Cheng 2024: raw input skip)
        self.final_fuse = nn.Sequential(
            nn.Conv2d(channels[0] + 1, channels[0], kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.final_conv = nn.Conv2d(channels[0], 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw_input = x

        # ---- Encoder ----
        skips = []
        x = self.stem(x)
        skips.append(x)

        for i, blocks in enumerate(self.enc_blocks):
            if i > 0:
                x = self.downsample[i - 1](x)
            for blk in blocks:
                x = blk(x)
            skips.append(x)

        # 16→8
        x = self.deep_pool(x)

        # Bottleneck: 8x8 分辨率下 Conv2d 就够了, 不需要 permute
        x = self.bottleneck(x)

        # ---- Decoder ----
        for i, blocks in enumerate(self.dec_blocks):
            x = self.upsample[i](x)
            skip = skips[len(self.enc_blocks) - i]
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode='nearest')
            x = torch.cat([x, skip], dim=1)
            for blk in blocks:
                x = blk(x)
            x = self.dec_reduce[i](x)

        # Raw input skip
        x = torch.cat([x, raw_input], dim=1)
        x = self.final_fuse(x)
        x = self.final_conv(x)

        return x


# ============================================================================
# Quick validation
# ============================================================================
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ConvNeXtUNet().to(device)
    inp = torch.randn(4, 1, 256, 256).to(device)
    out = model(inp)

    params = sum(p.numel() for p in model.parameters())
    print(f"\n  ConvNeXt U-Net")
    print(f"  Input: {inp.shape} -> Output: {out.shape}")
    print(f"  Params: {params:,}")

    # Compare with CNN
    from model import SeismicModifiedUNet
    cnn = SeismicModifiedUNet()
    cnn_params = sum(p.numel() for p in cnn.parameters())
    print(f"  CNN params: {cnn_params:,}")
    print(f"  ConvNeXt/CNN ratio: {params/cnn_params:.1f}x")

    if inp.shape == out.shape:
        print(f"  OK: shape match")
    else:
        print(f"  ERROR: shape mismatch!")
