"""
================================================================================
 Swin Transformer U-Net — 面向地震去噪的全局感受野骨架
 用 Window Self-Attention 替代纯卷积, 探索对地震同相轴长程结构的建模能力

 核心改进:
   CNN U-Net: 3×3 卷积 → 感受野 ~32 像素 (5层后)
   Swin U-Net: 窗口自注意力 → 每个 token 看整个窗口 + 跨窗口连接

 对地震数据的意义:
   - 同相轴是长程连续几何结构，CNN 容易"只看到片段"
   - 自注意力天然捕捉全局空间关系 → 小样本下泛化更好
   - 窗口分块避免 O(N²) 复杂度 → 256×256 可训练

 结构 (与 model.py 严格对应):
   输入 [B,1,256,256] → PatchEmbed → [B,48,256,256]
   Enc1 (Swin×2) → Enc2 (Swin×2 + Merge) → ... → Bottleneck
   Dec4 → Dec3 → ... → Dec1 + raw_input skip → 输出

 引用: Liu et al. (2021) Swin Transformer, ICCV, Best Paper
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import numpy as np
from typing import Tuple


# ============================================================================
# 窗口工具函数
# ============================================================================

def window_partition(x: torch.Tensor, window_size) -> torch.Tensor:
    """
    将 (B, C, H, W) 切分为窗口。
    window_size: int (正方形) 或 tuple (wh, ww) (矩形)
    """
    if isinstance(window_size, int):
        wh = ww = window_size
    else:
        wh, ww = window_size
    B, C, H, W = x.shape
    x = x.view(B, C, H // wh, wh, W // ww, ww)
    windows = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, wh, ww)
    return windows


def window_reverse(windows: torch.Tensor, window_size, H: int, W: int) -> torch.Tensor:
    """窗口 → 原图"""
    if isinstance(window_size, int):
        wh = ww = window_size
    else:
        wh, ww = window_size
    B = int(windows.shape[0] / (H * W / wh / ww))
    x = windows.view(B, H // wh, W // ww, -1, wh, ww)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous().view(B, -1, H, W)
    return x


# ============================================================================
# 窗口多头自注意力
# ============================================================================

class WindowAttention(nn.Module):
    """
    窗口内多头自注意力 + 相对位置编码

    参数:
        dim: 输入通道数
        window_size: 窗口大小 (默认 8)
        num_heads: 注意力头数
    """

    def __init__(self, dim: int, window_size=8, num_heads: int = 6):
        super().__init__()
        self.dim = dim
        if isinstance(window_size, int):
            self.wh = self.ww = window_size
        else:
            self.wh, self.ww = window_size
        self.window_size = max(self.wh, self.ww)  # for compatibility
        self.num_heads = num_heads
        self.window_tokens = self.wh * self.ww
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # 相对位置偏置表 (可学习, 矩形适配)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.wh - 1) * (2 * self.ww - 1), num_heads)
        )
        # 相对位置索引
        coords_h = torch.arange(self.wh)
        coords_w = torch.arange(self.ww)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = coords.reshape(2, -1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.wh - 1
        relative_coords[:, :, 1] += self.ww - 1
        relative_coords[:, :, 0] *= 2 * self.ww - 1
        self.register_buffer('relative_position_index', relative_coords.sum(-1))

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        B_, N, C = x.shape  # N = wh * ww
        T = self.window_tokens

        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # 相对位置偏置
        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        rpb = rpb.view(T, T, -1)
        rpb = rpb.permute(2, 0, 1).contiguous().unsqueeze(0)
        attn = attn + rpb

        # ★ SW-MSA 掩码: 阻断跨区域注意力
        if mask is not None:
            nW = mask.shape[0]
            B = B_ // nW
            attn = attn.view(B, nW, self.num_heads, T, T)
            attn = attn + mask.view(1, nW, 1, T, T)
            attn = attn.view(B_, self.num_heads, T, T)

        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)


# ============================================================================
# Swin Transformer Block
# ============================================================================

class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer 块: W-MSA (窗口注意力) + SW-MSA (移位窗口注意力)

    关键修正: SW-MSA 时加入 attention mask，阻止 torch.roll 循环移位
    导致的不同空间区域 tokens 之间的注意力计算。
    浅层强信号和深层弱信号在物理上不应互相注意。

    参数:
        dim: 通道数
        input_resolution: 输入特征图尺寸 (H, W)
        window_size: 窗口大小
        num_heads: 注意力头数
        shift_size: 移位大小 (0=不移动, ws//2=移位窗口)
        mlp_ratio: MLP 隐藏层倍数
    """

    def __init__(self, dim: int, input_resolution: Tuple[int, int],
                 window_size=8, num_heads: int = 6,
                 shift_size=0, mlp_ratio: float = 2.0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        if isinstance(window_size, int):
            self.wh = self.ww = window_size
        else:
            self.wh, self.ww = window_size
        if isinstance(shift_size, int):
            self.shift_h = self.shift_w = shift_size
        else:
            self.shift_h, self.shift_w = shift_size
        self.window_tokens = self.wh * self.ww

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, (self.wh, self.ww), num_heads)

        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

        # ---- 预计算 SW-MSA 注意力掩码 (矩形适配) ----
        if self.shift_h > 0 or self.shift_w > 0:
            H, W = input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.wh),
                        slice(-self.wh, -self.shift_h),
                        slice(-self.shift_h, None))
            w_slices = (slice(0, -self.ww),
                        slice(-self.ww, -self.shift_w),
                        slice(-self.shift_w, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(
                img_mask.permute(0, 3, 1, 2), (self.wh, self.ww))
            mask_windows = mask_windows.view(-1, self.wh * self.ww)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
            attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer('attn_mask', attn_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        shortcut = x
        T = self.window_tokens

        x = x.permute(0, 2, 3, 1)
        x = self.norm1(x)

        if self.shift_h > 0 or self.shift_w > 0:
            x = torch.roll(x, shifts=(-self.shift_h, -self.shift_w), dims=(1, 2))

        x = x.permute(0, 3, 1, 2)
        x_windows = window_partition(x, (self.wh, self.ww))
        x_windows = x_windows.view(-1, C, T).transpose(1, 2)

        attn_out = self.attn(x_windows, self.attn_mask)

        attn_out = attn_out.transpose(1, 2).view(-1, C, self.wh, self.ww)
        x = window_reverse(attn_out, (self.wh, self.ww), H, W)

        if self.shift_h > 0 or self.shift_w > 0:
            x = x.permute(0, 2, 3, 1)
            x = torch.roll(x, shifts=(self.shift_h, self.shift_w), dims=(1, 2))
            x = x.permute(0, 3, 1, 2)

        x = shortcut + x

        x_norm = self.norm2(x.permute(0, 2, 3, 1))
        mlp_out = self.mlp(x_norm).permute(0, 3, 1, 2)
        x = x + mlp_out

        return x


# ============================================================================
# 下采样 / 上采样
# ============================================================================

class PatchMerging(nn.Module):
    """空间减半 + 通道翻倍 (类似 CNN 的 MaxPool + Conv)"""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.reduction = nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.reduction(x)


class PatchExpanding(nn.Module):
    """空间翻倍 + 通道减半"""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.expand = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.expand(x)


# ============================================================================
# Swin U-Net 主网络
# ============================================================================

class SwinUNet(nn.Module):
    """
    Swin Transformer U-Net — 用于地震数据去噪

    结构 (5 层, 与 model.py SeismicModifiedUNet 对应):
      enc1: PatchEmbed 48ch + Swin×2 [256]
      enc2: Merge 96ch  + Swin×2 [128]
      enc3: Merge 144ch + Swin×2 [64]
      enc4: Merge 192ch + Swin×2 [32]
      enc5: Merge 240ch + Swin×2 [16]
      bottleneck: Swin×2 [8]
      dec5→dec1: Expand + Swin×2, skip concat
      最外层: concat raw_input → final_conv

    参数:
        window_size: 注意力窗口大小 (8 = 32×32 窗口)
        num_heads: 每层注意力头数列表
        depths: 每层 Swin block 数量
    """

    def __init__(self,
                 window_sizes=None,  # 每层窗口尺寸, None=默认
                 bottleneck_window=(4, 4),  # bottleneck 窗口 (8×8 分辨率)
                 channels: Tuple[int, ...] = (32, 64, 96, 128, 160),
                 num_heads: Tuple[int, ...] = (4, 4, 4, 4, 4),
                 depths: Tuple[int, ...] = (2, 2, 2, 2, 2)):
        super().__init__()
        if window_sizes is None:
            # 默认: Stage 1/2=8×8, Stage 3/4/5=16×4 (各向异性, 16×16分辨率可容纳)
            window_sizes = [(8, 8), (8, 8), (16, 4), (16, 4), (8, 4)]
        self.window_sizes = window_sizes
        self.bottleneck_window = bottleneck_window
        resolutions = [256, 128, 64, 32, 16]  # 各层空间尺寸

        # ---- Encoder ----
        self.patch_embed = nn.Conv2d(1, channels[0], kernel_size=3, padding=1)

        self.enc_blocks = nn.ModuleList()
        self.merges = nn.ModuleList()

        for i in range(len(channels)):
            in_ch = channels[i - 1] if i > 0 else channels[0]
            out_ch = channels[i]
            if i > 0:
                self.merges.append(PatchMerging(in_ch, out_ch))
            ws = window_sizes[i]
            res = resolutions[i]
            blocks = nn.ModuleList()
            for j in range(depths[i]):
                shift = (0, 0) if j % 2 == 0 else (ws[0] // 2, ws[1] // 2)
                blocks.append(SwinTransformerBlock(
                    out_ch, (res, res), ws, num_heads[i], shift))
            self.enc_blocks.append(blocks)

        # 最深层池化: 16→8
        self.deep_pool = nn.Conv2d(channels[-1], channels[-1], kernel_size=3, stride=2, padding=1)

        # ---- Bottleneck ----
        ws_bn = self.bottleneck_window
        res_bn = resolutions[-1] // 2  # 8
        self.bottleneck = nn.ModuleList([
            SwinTransformerBlock(channels[-1], (res_bn, res_bn), ws_bn, num_heads[-1], (0, 0)),
            SwinTransformerBlock(channels[-1], (res_bn, res_bn), ws_bn, num_heads[-1],
                                 (ws_bn[0] // 2, ws_bn[1] // 2)),
        ])

        # ---- Decoder ----
        # 解码器结构: 上采样 → cat(skip) → Swin blocks → 通道缩减
        # i=0 对应最深层(8×8→16×16), i=4 对应最浅层(128×128→256×256)
        self.expands = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.dec_reduce = nn.ModuleList()  # 通道缩减 (cat后→下一层输入)

        for i in range(len(channels)):
            # 当前层通道 = channels[4-i] (从深到浅)
            ch = channels[len(channels) - 1 - i]
            # skip 通道 = 同分辨率编码器输出 (= ch)
            # expand: 上一层输出 → ch (匹配 skip 尺寸)
            prev_ch = channels[len(channels) - i] if i > 0 else channels[-1]
            self.expands.append(PatchExpanding(prev_ch, ch))

            # cat(expand_out[ch] + skip[ch]) = 2*ch → Swin block
            ws = window_sizes[len(channels) - 1 - i]
            res = resolutions[len(channels) - 1 - i]
            blocks = nn.ModuleList()
            for j in range(depths[len(channels) - 1 - i]):
                shift = (0, 0) if j % 2 == 0 else (ws[0] // 2, ws[1] // 2)
                blocks.append(SwinTransformerBlock(
                    ch * 2, (res, res), ws,
                    num_heads[len(channels) - 1 - i], shift))
            self.dec_blocks.append(blocks)

            # 通道缩减: 2*ch → ch (供下一层上采样用)
            self.dec_reduce.append(
                nn.Conv2d(ch * 2, ch, kernel_size=1))

        # ---- 最外层 (Cheng 2024 设计: 直连原始输入) ----
        self.final_fuse = nn.Sequential(
            nn.Conv2d(channels[0] + 1, channels[0], kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.final_conv = nn.Conv2d(channels[0], 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw_input = x

        # ---- Encoder ----
        skips = []
        x = self.patch_embed(x)  # (B, 48, 256, 256)
        skips.append(x)

        for i, blocks in enumerate(self.enc_blocks):
            for blk in blocks:
                x = blk(x)
            skips.append(x)
            if i < len(self.merges):
                x = self.merges[i](x)

        # 16→8 池化
        x = self.deep_pool(x)

        # ---- Bottleneck ----
        for blk in self.bottleneck:
            x = blk(x)

        # ---- Decoder ----
        for i, blocks in enumerate(self.dec_blocks):
            x = self.expands[i](x)  # 上采样
            skip = skips[len(self.enc_blocks) - i]  # 同层 skip
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='nearest')
            x = torch.cat([x, skip], dim=1)
            for blk in blocks:
                x = blk(x)
            x = self.dec_reduce[i](x)  # 2*ch → ch, 供下一层

        # ---- 最外层 skip: 直连 raw_input ----
        x = torch.cat([x, raw_input], dim=1)
        x = self.final_fuse(x)
        x = self.final_conv(x)

        return x


# ============================================================================
# 快速验证
# ============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SwinUNet().to(device)
    inp = torch.randn(4, 1, 256, 256).to(device)
    out = model(inp)

    params = sum(p.numel() for p in model.parameters())
    print(f"\n  Swin U-Net 验证:")
    print(f"  输入: {inp.shape} → 输出: {out.shape}")
    print(f"  参数量: {params:,}")

    if inp.shape == out.shape:
        print(f"  ✅ 尺寸对齐, 前向通过")
    else:
        print(f"  ❌ 尺寸不匹配!")
