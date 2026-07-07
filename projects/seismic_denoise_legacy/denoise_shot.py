"""
全炮去噪: 滑动窗口推理 + 重叠拼接
用法: python denoise_shot.py -m <模型路径> -s <炮号>
"""

import sys, os, numpy as np
import torch, argparse, scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'breakthrough'))
from model import SeismicModifiedUNet
from swin_unet import SwinUNet
from convnext_unet import ConvNeXtUNet

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--model', required=True, help='Model .pth path')
parser.add_argument('-s', '--shot', type=int, default=1, help='Shot number (1-16)')
parser.add_argument('-e', '--noise', type=float, default=25, help='Noise level e')
parser.add_argument('-t', '--model-type', default='cnn',
                    choices=['cnn', 'swin_square', 'swin_aniso', 'convnext'],
                    help='Model architecture')
parser.add_argument('--stride', type=int, default=64, help='Sliding stride')
parser.add_argument('--patch', type=int, default=256, help='Patch size')
parser.add_argument('--data-dir', type=str, default='.',
                    help='Directory containing mar_XX.mat files (default: .)')
parser.add_argument('--tag', type=str, default=None,
                    help='Output filename tag (default: auto from model-type)')
args = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# 加载模型
if args.model_type == 'swin_square':
    model = SwinUNet(window_sizes=[(8,8)]*5, bottleneck_window=(4,4)).to(DEVICE)
elif args.model_type == 'swin_aniso':
    model = SwinUNet().to(DEVICE)
elif args.model_type == 'convnext':
    model = ConvNeXtUNet().to(DEVICE)
else:
    model = SeismicModifiedUNet().to(DEVICE)
model.load_state_dict(torch.load(args.model, map_location=DEVICE, weights_only=True))
model.eval()

# 加载单炮数据
file_path = f'{args.data_dir}/mar_{args.shot:02d}.mat'
mat = sio.loadmat(file_path)
clean = mat['label'].astype(np.float32)  # (1500, 384)
H, W = clean.shape
print(f"Shot {args.shot}: {H}×{W}")

# 加噪声
std = np.std(clean)
np.random.seed(42)
noisy = clean + 0.01 * args.noise * std * np.random.randn(H, W)

# 滑动窗口推理
P, S = args.patch, args.stride
denoised = np.zeros_like(noisy)
weight = np.zeros_like(noisy)  # 重叠区域加权平均

n_patches = 0
for i in range(0, H - P + 1, S):
    for j in range(0, W - P + 1, S):
        patch = noisy[i:i+P, j:j+P]
        inp = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
        with torch.no_grad():
            out = model(inp).squeeze().cpu().numpy()

        # Hanning 窗平滑拼接 (避免边界伪影)
        window = np.outer(np.hanning(P), np.hanning(P))
        denoised[i:i+P, j:j+P] += out * window
        weight[i:i+P, j:j+P] += window
        n_patches += 1

# 归一化
denoised /= (weight + 1e-8)
print(f"Patches: {n_patches} ({H//S}×{W//S})")

# 指标
from metrics import compute_snr, compute_ssim
snr_before = compute_snr(clean, noisy)
snr_after  = compute_snr(clean, denoised)
ssim_val   = compute_ssim(clean, denoised)
noise_removed = noisy - denoised
residual_corr = np.corrcoef(noise_removed.flatten(), clean.flatten())[0, 1]

print(f"\nSNR: {snr_before:.1f} → {snr_after:.1f} dB (gain {snr_after-snr_before:+.1f})")
print(f"SSIM: {ssim_val:.4f}, Residual corr: {residual_corr:.4f}")

# 可视化
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
vm = np.std(clean) * 3

axes[0,0].imshow(clean, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
axes[0,0].set_title(f'Clean (Shot {args.shot})', fontsize=12, fontweight='bold')
axes[0,0].set_xlabel('Trace'); axes[0,0].set_ylabel('Time')

axes[0,1].imshow(noisy, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
axes[0,1].set_title(f'Noisy (e={args.noise}, SNR={snr_before:.1f} dB)', fontsize=12)

axes[0,2].imshow(denoised, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
axes[0,2].set_title(f'Denoised (SNR={snr_after:.1f} dB, SSIM={ssim_val:.3f})', fontsize=12)

# 残差
axes[1,0].imshow(noise_removed, cmap='RdBu', aspect='auto', vmin=-vm/2, vmax=vm/2)
axes[1,0].set_title(f'Removed Noise (corr={residual_corr:.3f})', fontsize=12)

# 单道对比 (中间道)
mid_trace = W // 2
t = np.arange(H)
axes[1,1].plot(t, clean[:, mid_trace], 'k', linewidth=0.8, alpha=0.7, label='Clean')
axes[1,1].plot(t, noisy[:, mid_trace], 'r', linewidth=0.5, alpha=0.5, label='Noisy')
axes[1,1].plot(t, denoised[:, mid_trace], 'b', linewidth=0.8, label='Denoised')
axes[1,1].set_title(f'Trace {mid_trace} Comparison')
axes[1,1].legend(fontsize=8)
axes[1,1].set_xlim(200, 600)  # 放大看细节

# 振幅直方图对比
axes[1,2].hist(clean.flatten(), bins=100, alpha=0.5, density=True, label='Clean', color='k')
axes[1,2].hist(noisy.flatten(), bins=100, alpha=0.3, density=True, label='Noisy', color='r')
axes[1,2].hist(denoised.flatten(), bins=100, alpha=0.5, density=True, label='Denoised', color='b')
axes[1,2].set_title('Amplitude Distribution')
axes[1,2].legend(fontsize=8)

fig.suptitle(f'Full Shot Denoising — Shot {args.shot} (Marmousi)\n'
             f'SNR: {snr_before:.1f} → {snr_after:.1f} dB, SSIM={ssim_val:.3f}',
             fontsize=14, fontweight='bold')
plt.tight_layout()
tag = args.tag or args.model_type
out_png = f'denoise_shot{args.shot:02d}_e{args.noise:.0f}_{tag}.png'
plt.savefig(out_png, dpi=200, bbox_inches='tight')
plt.close()
print(f"\n[Save] {out_png}")
