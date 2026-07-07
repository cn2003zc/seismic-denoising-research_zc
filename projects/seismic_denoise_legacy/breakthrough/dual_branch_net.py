"""
================================================================================
 Dual-Branch Network: Signal + Ground Roll Decomposition
================================================================================
 双分支网络, 复用 Cheng (2024) U-Net 的 encoder, 加两个解码头。

 架构:
                     Input x [B,1,256,256]
                          |
                      Encoder (共享)
                     /          \\
                   /              \\
         Signal Head           GR Head
         (decoder_s)           (decoder_g)
           |                      |
         ŝ (signal)            ĝ (GR)
           |                      |
           +---------- ĝ + ŝ ≈ x (重构约束)

 设计要点:
   1. 共享 encoder: 两种成分都来自同一输入, 共享特征提取
   2. 独立 decoder: 信号和 GR 有不同的物理特性, 需要不同的重建策略
   3. GR 分支受 FK 教师监督 (只在锥区)
   4. Signal 分支受 N2N 监督 (在信号区, 目标被 GR 分支清洗)
   5. 重构约束: ŝ + ĝ ≈ x (防止信息泄漏)

 与 FK Loss 的区别:
   - FK Loss: 在 output 上施加梯度约束 (失败)
   - 双分支:  ĝ 分支直接学习 FK 教师的输出 (监督, 非梯度)
================================================================================
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv + LeakyReLU, 保持尺寸"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )
    def forward(self, x):
        return self.block(x)


class DualBranchUNet(nn.Module):
    """
    双分支 U-Net: 共享 encoder + 独立 signal/GR decoder。

    参数量与原 SeismicModifiedUNet 相当 (两个 decoder 约增加 50% 参数),
    仍在 12GB GPU 可承受范围内。
    """

    def __init__(self, base_ch=48):
        """
        Args:
            base_ch: 基础通道数 (与 SeismicModifiedUNet 对齐, 默认 48)
        """
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch*2, base_ch*3, base_ch*4, base_ch*5

        # ==================================================================
        # 共享 Encoder (与 SeismicModifiedUNet 完全一致)
        # ==================================================================
        self.enc1 = ConvBlock(1, c1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = ConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = ConvBlock(c2, c3)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = ConvBlock(c3, c4)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.enc5 = ConvBlock(c4, c5)
        self.pool5 = nn.MaxPool2d(2, 2)

        self.bottleneck = ConvBlock(c5, c5)

        # ==================================================================
        # Signal Decoder (N2N 监督, 保留反射结构)
        # ==================================================================
        self.up5_s = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec5_s = ConvBlock(c5 + c5, c4)
        self.up4_s = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec4_s = ConvBlock(c4 + c4, c3)
        self.up3_s = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec3_s = ConvBlock(c3 + c3, c2)
        self.up2_s = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec2_s = ConvBlock(c2 + c2, c1)
        self.up1_s = nn.Upsample(scale_factor=2, mode='nearest')
        # Raw input skip (Cheng 2024)
        self.dec1_s = ConvBlock(c1 + 1, c1)
        self.final_s = nn.Conv2d(c1, 1, kernel_size=3, padding=1)

        # ==================================================================
        # GR Decoder (FK 教师监督, 学习锥区能量)
        # ==================================================================
        self.up5_g = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec5_g = ConvBlock(c5 + c5, c4)
        self.up4_g = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec4_g = ConvBlock(c4 + c4, c3)
        self.up3_g = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec3_g = ConvBlock(c3 + c3, c2)
        self.up2_g = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec2_g = ConvBlock(c2 + c2, c1)
        self.up1_g = nn.Upsample(scale_factor=2, mode='nearest')
        # Raw input skip
        self.dec1_g = ConvBlock(c1 + 1, c1)
        self.final_g = nn.Conv2d(c1, 1, kernel_size=3, padding=1)

    def _encode(self, x):
        """共享 encoder, 返回各层特征"""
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
        b = self.bottleneck(p5)
        return x, e1, e2, e3, e4, e5, b

    def _decode_signal(self, features, raw_input):
        """Signal decoder"""
        _, e1, e2, e3, e4, e5, b = features
        d5 = self.up5_s(b)
        d5 = torch.cat([d5, e5], dim=1)
        d5 = self.dec5_s(d5)
        d4 = self.up4_s(d5)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4_s(d4)
        d3 = self.up3_s(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3_s(d3)
        d2 = self.up2_s(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2_s(d2)
        d1 = self.up1_s(d2)
        d1 = torch.cat([d1, raw_input], dim=1)
        d1 = self.dec1_s(d1)
        return self.final_s(d1)

    def _decode_gr(self, features, raw_input):
        """GR decoder"""
        _, e1, e2, e3, e4, e5, b = features
        d5 = self.up5_g(b)
        d5 = torch.cat([d5, e5], dim=1)
        d5 = self.dec5_g(d5)
        d4 = self.up4_g(d5)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4_g(d4)
        d3 = self.up3_g(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3_g(d3)
        d2 = self.up2_g(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2_g(d2)
        d1 = self.up1_g(d2)
        d1 = torch.cat([d1, raw_input], dim=1)
        d1 = self.dec1_g(d1)
        return self.final_g(d1)

    def forward(self, x):
        """
        Args:
            x: [B, 1, H, W] noisier input

        Returns:
            s_hat: [B, 1, H, W] signal 分支输出
            g_hat: [B, 1, H, W] GR 分支输出
        """
        raw_input = x
        features = self._encode(x)
        s_hat = self._decode_signal(features, raw_input)
        g_hat = self._decode_gr(features, raw_input)
        return s_hat, g_hat

    def predict(self, x):
        """
        推理时返回 signal 分支输出 s_hat 作为去噪结果。

        为什么用 s_hat 而非 (x - g_hat):
          - s_hat 被 N2N loss 监督去匹配 y = clean + noise1 (不含 GR)
          - N2N 的核心是从 noisier → noisy, 网络学会去除 noise2 级别噪声
          - 因此 s_hat 比 noisier (含 GR + noise1 + noise2) 更干净
          - s_hat 同时去除了 GR (通过重构约束耦合) 和 noise2 (通过 N2N)
          - 而 (x - g_hat) 只去除了 GR, 仍含 noise1 + noise2

        s_hat 的噪声水平:
          - 训练目标 y = clean + noise1, s_hat ≈ y → 含 noise1 级别噪声
          - 但 N2N 理论保证 E[f(noisier)] → clean (noise1 在期望意义下被平均)
          - 推理时单次前向, s_hat 比 y 更接近 clean
        """
        s_hat, g_hat = self.forward(x)
        return s_hat


# ============================================================================
# Sanity check
# ============================================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  Dual-Branch U-Net — Sanity Check")
    print("=" * 60)

    inp = torch.randn(8, 1, 256, 256)
    model = DualBranchUNet(base_ch=48)
    s_hat, g_hat = model(inp)

    params = sum(p.numel() for p in model.parameters())
    print(f"  Input  : {inp.shape}")
    print(f"  Signal : {s_hat.shape}")
    print(f"  GR     : {g_hat.shape}")
    print(f"  Params : {params:,}")

    # 对比原 U-Net 参数量
    from model import SeismicModifiedUNet
    orig = SeismicModifiedUNet()
    orig_params = sum(p.numel() for p in orig.parameters())
    print(f"  Original U-Net params: {orig_params:,}")
    print(f"  Dual-branch overhead: {(params - orig_params)/orig_params*100:.1f}%")

    # 梯度检查
    loss = torch.mean(s_hat) + torch.mean(g_hat)
    loss.backward()
    grad_ok = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    print(f"  Gradient check: {'[PASS]' if grad_ok else '[FAIL]'}")
    print("=" * 60)
