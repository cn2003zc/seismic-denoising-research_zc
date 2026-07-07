"""
================================================================================
 5-layer U-Net — Cheng et al. (2024) Geophysics, Figure 4 reproduction
================================================================================

 Reference: Cheng et al. (2024), "Self-supervised seismic data denoising
 based on Noisier2Noise and iterative data refinement", Geophysics, 89(6), V591-V603.

 Architecture (strictly following the paper's Figure 4):
   - 5-layer encoder-decoder (one more than standard U-Net)
   - Raw input skip: concatenate original noisy input to final decoder layer
     (Cheng 2024 design — preserves high-frequency details through the bottleneck)
   - LeakyReLU(0.1) for all activations
   - Upsample(nearest) + Conv instead of ConvTranspose2d (avoids checkerboard artifacts)
   - No BatchNorm (preserves seismic amplitude dynamic range)

 Data flow:

   Input x [B, 1, 256, 256]
   |
   +--> e1 [B, 48,  256, 256] --------------------------------------+
   |   pool1 (256->128)                                              |
   |   e2 [B, 96,  128, 128] ---------------------------+            |
   |   pool2 (128->64)                                    |            |
   |   e3 [B, 144, 64,  64]  -----------------+           |            |
   |   pool3 (64->32)                           |           |            |
   |   e4 [B, 192, 32,  32]  --------+           |           |            |
   |   pool4 (32->16)                 |           |           |            |
   |   e5 [B, 240, 16,  16]  ---+     |           |           |            |
   |   pool5 (16->8)             |     |           |           |            |
   |   bottleneck [B,240,8,8]    |     |           |           |            |
   |   up5 (8->16)               |     |           |           |            |
   |   cat(up5, e5) -> d5 -------+     |           |           |            |
   |   up4 (16->32)                     |           |           |            |
   |   cat(up4, e4) -> d4 -------------+           |           |            |
   |   up3 (32->64)                                 |           |            |
   |   cat(up3, e3) -> d3 -------------------------+           |            |
   |   up2 (64->128)                                           |            |
   |   cat(up2, e2) -> d2 ------------------------------------+            |
   |   up1 (128->256)                                                       |
   |   cat(up1, raw_input[1ch]) -> d1  -------- Cheng 2024 design ---------+
   |   final_conv
   v
   Output [B, 1, 256, 256]

 Channel dimensions:
   Level | Encoder     | Skip concat      | Decoder in      | Decoder out
   ------+-------------+------------------+-----------------+-------------
   L1    | 1 -> 48     | 48 + raw(1) = 49 | 48 + 1 = 49     | 48 -> 1
   L2    | 48 -> 96    | 96 + 96 = 192    | 96 + 96 = 192   | 96 -> 48
   L3    | 96 -> 144   | 144 + 144 = 288  | 144 + 144 = 288 | 144 -> 96
   L4    | 144 -> 192  | 192 + 192 = 384  | 192 + 192 = 384 | 192 -> 144
   L5    | 192 -> 240  | 240 + 240 = 480  | 240 + 240 = 480 | 240 -> 192
   Bott. |             |                  | 240             | 240 -> 240
================================================================================
"""

import torch
import torch.nn as nn


class SeismicModifiedUNet(nn.Module):
    """
    5-layer U-Net for seismic data denoising.
    Reproduces the architecture from Cheng et al. (2024) Geophysics, Figure 4.

    Design choices (from Cheng 2024):
      1. 5 downsampling layers (standard U-Net uses 4) — larger receptive field
      2. LeakyReLU(0.1) instead of ReLU — avoids dead neurons
      3. Upsample+Conv instead of ConvTranspose2d — avoids checkerboard artifacts
      4. Raw input skip to final decoder layer — Cheng 2024 key contribution
      5. No BatchNorm — seismic amplitudes have large dynamic range
    """

    def __init__(self):
        super(SeismicModifiedUNet, self).__init__()

        # ==================================================================
        # Encoder — 5 stages of Conv(3x3) + LeakyReLU + MaxPool(2x2)
        # ==================================================================

        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = nn.Sequential(
            nn.Conv2d(96, 144, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4 = nn.Sequential(
            nn.Conv2d(144, 192, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc5 = nn.Sequential(
            nn.Conv2d(192, 240, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)

        # ==================================================================
        # Bottleneck — feature refinement at 8x8 (smallest spatial scale)
        # ==================================================================
        self.bottleneck = nn.Sequential(
            nn.Conv2d(240, 240, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )

        # ==================================================================
        # Decoder — 5 stages of Upsample(nearest, 2x) + Conv + Skip Concat
        # ==================================================================

        self.up5 = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec5 = nn.Sequential(
            nn.Conv2d(240 + 240, 192, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )

        self.up4 = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec4 = nn.Sequential(
            nn.Conv2d(192 + 192, 144, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )

        self.up3 = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec3 = nn.Sequential(
            nn.Conv2d(144 + 144, 96, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )

        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec2 = nn.Sequential(
            nn.Conv2d(96 + 96, 48, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )

        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')

        # Cheng 2024 raw-input skip: concat original 1-channel input
        # to the final decoder stage (48 + 1 = 49 input channels)
        self.dec1 = nn.Sequential(
            nn.Conv2d(48 + 1, 48, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )

        # Output layer: 48ch -> 1ch (linear, no activation — seismic
        # amplitudes can be positive or negative)
        self.final_conv = nn.Conv2d(48, 1, kernel_size=3, padding=1)

    def forward(self, x):
        """
        Args:
            x: Tensor [B, 1, 256, 256] — noisy/noisier seismic patch
        Returns:
            Tensor [B, 1, 256, 256] — denoised output
        """
        raw_input = x

        # ---- Encoder ----
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        e4 = self.enc4(p3)
        p4 = self.pool4(e4)

        e5 = self.enc5(p4)
        p5 = self.pool5(e5)

        # ---- Bottleneck ----
        b = self.bottleneck(p5)

        # ---- Decoder ----
        d5 = self.up5(b)
        d5 = torch.cat([d5, e5], dim=1)
        d5 = self.dec5(d5)

        d4 = self.up4(d5)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        # Cheng 2024 raw-input skip: let the network learn how much
        # high-frequency detail to retain from the original input
        d1 = torch.cat([d1, raw_input], dim=1)
        d1 = self.dec1(d1)

        out = self.final_conv(d1)

        return out


# ============================================================================
# Sanity check
# ============================================================================
if __name__ == '__main__':
    inp = torch.randn(16, 1, 256, 256)
    model = SeismicModifiedUNet()
    out = model(inp)

    params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*55}")
    print(f"  5-layer U-Net (Cheng 2024) — Sanity Check")
    print(f"{'='*55}")
    print(f"  Input  : {inp.shape}")
    print(f"  Output : {out.shape}")
    print(f"  Params : {params:,}")
    print(f"  {'[PASS]' if inp.shape == out.shape else '[FAIL]'}")
    print(f"{'='*55}\n")
