"""
================================================================================
 传统基线评估: F-K 滤波 + 小波阈值 vs 深度学习模型

 用法:
   python baselines/eval_baselines.py                          # 仅传统方法
   python baselines/eval_baselines.py -m model.pth             # +CNN 对比
   python baselines/eval_baselines.py -m model.pth --swin swin.pth  # +全部

 输出: baselines_comparison.json + baselines_comparison.png
================================================================================
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import json, argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import SeismicModifiedUNet
from metrics import compute_snr, compute_ssim
from baselines.traditional_baselines import fk_filter, wavelet_denoise

# ============================================================================
# 参数
# ============================================================================

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--model', type=str, default=None,
                    help='CNN model .pth path (optional)')
parser.add_argument('--swin', type=str, default=None,
                    help='Swin model .pth path (optional)')
parser.add_argument('--data', default='marmousi_clean_patches.npy')
parser.add_argument('--noise', '-e', type=float, default=15)
parser.add_argument('--test-shots', type=int, default=2)
parser.add_argument('--patches-per-shot', type=int, default=180)
parser.add_argument('--samples', '-n', type=int, default=100)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--no-gr', action='store_true',
                    help='Disable ground-roll (pure Gaussian noise only)')
args = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}  |  Ground-roll: {not args.no_gr}")

# ============================================================================
# 1. 测试数据 (炮级分割)
# ============================================================================

clean_all = np.load(args.data).astype(np.float32)
total = len(clean_all)
n_shots = total // args.patches_per_shot
test_start = max(0, (n_shots - args.test_shots) * args.patches_per_shot)
test_indices = list(range(test_start, total))

np.random.seed(args.seed)
n_test = min(args.samples, len(test_indices))
chosen = np.random.choice(test_indices, size=n_test, replace=False)

clean_test = clean_all[chosen]
noisy_test = np.zeros_like(clean_test)

# 合成地滚波 (与 make_groundroll.py 参数一致, 固定 seed 保证可复现)
if not args.no_gr:
    from breakthrough.make_groundroll import generate_ground_roll_patch

print(f"Test: {n_test} patches from shots {n_shots - args.test_shots + 1}-{n_shots}")

for i in range(n_test):
    x = clean_test[i]
    std_x = np.std(x)

    # 随机噪声
    noise = 0.01 * args.noise * std_x * np.random.randn(*x.shape)

    # 地滚波 (与训练数据生成逻辑一致)
    if not args.no_gr:
        gr = generate_ground_roll_patch() * std_x
    else:
        gr = 0.0

    noisy_test[i] = x + noise + gr

snr_before_vals = [compute_snr(clean_test[i], noisy_test[i]) for i in range(n_test)]
snr_before = np.mean(snr_before_vals)
print(f"  Noisy baseline: SNR={snr_before:.1f} dB")

# ============================================================================
# 2. 传统基线
# ============================================================================

all_results = []

# ---- FK 滤波 ----
print("  FK Filter...")
fk_out = np.zeros_like(clean_test)
for i in range(n_test):
    fk_out[i] = fk_filter(noisy_test[i], dt=0.004, dx=25.0, v_gr_max=1200)
snr_fk = np.mean([compute_snr(clean_test[i], fk_out[i]) for i in range(n_test)])
ssim_fk = np.mean([compute_ssim(clean_test[i], fk_out[i]) for i in range(n_test)])
all_results.append({'name': 'FK Filter (hard)', 'snr': snr_fk,
                    'snr_gain': snr_fk - snr_before, 'ssim': ssim_fk, 'params': 'n/a'})
print(f"    SNR={snr_fk:.1f}  gain={snr_fk-snr_before:+.1f} dB  SSIM={ssim_fk:.3f}")

# ---- 小波阈值 ----
print("  Wavelet...")
wv_out = np.zeros_like(clean_test)
for i in range(n_test):
    wv_out[i] = wavelet_denoise(noisy_test[i], wavelet='db8', level=4, mode='soft')
snr_wv = np.mean([compute_snr(clean_test[i], wv_out[i]) for i in range(n_test)])
ssim_wv = np.mean([compute_ssim(clean_test[i], wv_out[i]) for i in range(n_test)])
all_results.append({'name': 'Wavelet (soft)', 'snr': snr_wv,
                    'snr_gain': snr_wv - snr_before, 'ssim': ssim_wv, 'params': 'n/a'})
print(f"    SNR={snr_wv:.1f}  gain={snr_wv-snr_before:+.1f} dB  SSIM={ssim_wv:.3f}")

# ============================================================================
# 3. 深度学习模型
# ============================================================================

def evaluate_dl_model(model_path, ModelClass, name, model_kwargs=None):
    """加载模型并评估"""
    print(f"  Loading {name}: {model_path}")
    if model_kwargs:
        model = ModelClass(**model_kwargs).to(DEVICE)
    else:
        model = ModelClass().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    out = np.zeros_like(clean_test)
    chunk = 32
    with torch.no_grad():
        for s in range(0, n_test, chunk):
            e = min(s + chunk, n_test)
            inp = torch.from_numpy(noisy_test[s:e]).unsqueeze(1).float().to(DEVICE)
            out[s:e] = model(inp).squeeze(1).cpu().numpy()

    snr = np.mean([compute_snr(clean_test[i], out[i]) for i in range(n_test)])
    ssim = np.mean([compute_ssim(clean_test[i], out[i]) for i in range(n_test)])
    all_results.append({'name': name, 'snr': snr, 'snr_gain': snr - snr_before,
                        'ssim': ssim, 'params': 'see text'})
    print(f"    SNR={snr:.1f}  gain={snr-snr_before:+.1f} dB  SSIM={ssim:.3f}")
    return out


dl_outputs = {}

# CNN
if args.model and os.path.exists(args.model):
    dl_outputs['CNN'] = evaluate_dl_model(args.model, SeismicModifiedUNet,
                                           'CNN (Cheng 2024)')

# Swin
if args.swin and os.path.exists(args.swin):
    from breakthrough.swin_unet import SwinUNet
    dl_outputs['Swin'] = evaluate_dl_model(args.swin, SwinUNet, 'Swin (ours)')

# ============================================================================
# 4. 汇总
# ============================================================================

print(f"\n{'='*65}")
gr_tag = 'GR + ' if not args.no_gr else ''
print(f"  Baseline Comparison ({gr_tag}noise e={args.noise})")
print(f"{'='*65}")
print(f"  {'Method':<24} {'SNR':>6} {'Gain':>7} {'SSIM':>6}")
print(f"  {'-'*46}")
for r in all_results:
    print(f"  {r['name']:<24} {r['snr']:>5.1f} {r['snr_gain']:>+6.1f} {r['ssim']:>6.3f}")
print(f"{'='*65}")

with open('baselines_comparison.json', 'w') as f:
    json.dump(all_results, f, indent=2)

# ============================================================================
# 5. 可视化
# ============================================================================

n_rows = 2 + len(all_results)
fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3 * n_rows))
if n_rows == 2:
    axes = axes.reshape(2, 4)

for col in range(4):
    idx = col * (n_test // 4)
    vm = np.std(clean_test[idx]) * 3

    axes[0, col].imshow(clean_test[idx], cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[0, col].set_title(f'Clean (#{chosen[idx]})'); axes[0, col].axis('off')

    axes[1, col].imshow(noisy_test[idx], cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
    axes[1, col].set_title(f'Noisy (SNR={snr_before_vals[idx]:.1f})'); axes[1, col].axis('off')

    for row, r in enumerate(all_results):
        out = None
        if 'FK Filter' in r['name']:
            out = fk_out[idx]
        elif 'Wavelet' in r['name']:
            out = wv_out[idx]
        elif 'CNN' in r['name'] and 'CNN' in dl_outputs:
            out = dl_outputs['CNN'][idx]
        elif 'Swin' in r['name'] and 'Swin' in dl_outputs:
            out = dl_outputs['Swin'][idx]

        if out is not None:
            snr_val = compute_snr(clean_test[idx], out)
            axes[row + 2, col].imshow(out, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)
            axes[row + 2, col].set_title(f"{r['name']} (SNR={snr_val:.1f})")
            axes[row + 2, col].axis('off')

plt.suptitle('Traditional Baselines vs Deep Learning', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('baselines_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Save] baselines_comparison.png, baselines_comparison.json")
