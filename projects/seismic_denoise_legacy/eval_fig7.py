"""
================================================================================
 Figure 7 风格评估: 多种噪声水平下的去噪性能曲线
 对应论文 Cheng et al. 2024, Geophysics

 测试噪声水平: 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55
 输出: SNR 曲线 + MAE 曲线 (类似论文 Figure 7a, 7b)

 用法: python eval_fig7.py -m results/original_14shot/model_idr.pth
================================================================================
"""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse, json, os
from model import SeismicModifiedUNet
from metrics import compute_snr

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--model', default='results_server/original_12shot/model_idr.pth',
                    help='Model path')
parser.add_argument('-t', '--tag', default='fig7', help='Output tag')
parser.add_argument('--data', default='marmousi_clean_patches.npy')
parser.add_argument('--test-shots', type=int, default=1,
                    help='Number of test shots (from end)')
parser.add_argument('--patches-per-shot', type=int, default=180)
parser.add_argument('--seed', type=int, default=42,
                    help='Random seed for reproducible noise (default: 42)')
args = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
print(f"Model: {args.model}")

# 加载模型
model = SeismicModifiedUNet().to(DEVICE)
model.load_state_dict(torch.load(args.model, map_location=DEVICE, weights_only=True))
model.eval()

# 加载测试数据 (最后 N 炮)
clean_all = np.load(args.data).astype(np.float32)
total = len(clean_all)
n_shots = total // args.patches_per_shot
test_start = (n_shots - args.test_shots) * args.patches_per_shot
clean_test = clean_all[test_start:]  # (N_test, 256, 256)
print(f"Test patches: {len(clean_test)} (shots {n_shots - args.test_shots + 1}-{n_shots})")

# 噪声水平列表
NOISE_LEVELS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]

# 固定随机种子保证可复现
np.random.seed(args.seed)

results = {'noise_e': [], 'snr_before': [], 'snr_after': [], 'snr_gain': [], 'mae': []}

print(f"\n{'='*60}")
print(f"  Testing at {len(NOISE_LEVELS)} noise levels...")
print(f"{'='*60}")

for e in NOISE_LEVELS:
    noisy_test = np.zeros_like(clean_test)
    denoised_test = np.zeros_like(clean_test)

    for i in range(len(clean_test)):
        x = clean_test[i]
        noise = 0.01 * e * np.std(x) * np.random.randn(*x.shape)
        noisy_test[i] = x + noise

        inp = torch.from_numpy(noisy_test[i]).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
        with torch.no_grad():
            denoised_test[i] = model(inp).squeeze().cpu().numpy()

    # 计算指标
    snr_before_vals = [compute_snr(clean_test[i], noisy_test[i])
                       for i in range(len(clean_test))]
    snr_after_vals  = [compute_snr(clean_test[i], denoised_test[i])
                       for i in range(len(clean_test))]
    mae_vals        = [np.mean(np.abs(clean_test[i] - denoised_test[i]))
                       for i in range(len(clean_test))]  # Mean Absolute Error

    results['noise_e'].append(e)
    results['snr_before'].append(float(np.mean(snr_before_vals)))
    results['snr_after'].append(float(np.mean(snr_after_vals)))
    results['snr_gain'].append(float(np.mean(snr_after_vals) - np.mean(snr_before_vals)))
    results['mae'].append(float(np.mean(mae_vals)))

    print(f"  e={e:3d}: SNR {np.mean(snr_before_vals):+.1f} -> "
          f"{np.mean(snr_after_vals):+.1f} dB  (gain {np.mean(snr_after_vals)-np.mean(snr_before_vals):+.1f})")

# ---- 画 Figure 7 风格双图 ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# (a) SNR 曲线
ax1.plot(results['noise_e'], results['snr_before'], 's-', color='#1f77b4',
         linewidth=2, markersize=8, label='Raw Noisy Data')
ax1.plot(results['noise_e'], results['snr_after'], 'o-', color='#d62728',
         linewidth=2, markersize=8, label='Our Method (Denoised)')
ax1.set_xlabel('Noise Level e', fontsize=12)
ax1.set_ylabel('S/N (dB)', fontsize=12)
ax1.set_title('(a) Denoising Performance (S/N)', fontsize=13)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
# 标注 SNR 提升
for i, e in enumerate(results['noise_e']):
    gain = results['snr_after'][i] - results['snr_before'][i]
    ax1.annotate(f'{gain:+.1f}', (e, results['snr_after'][i]),
                 textcoords="offset points", xytext=(0, 10), fontsize=7,
                 ha='center', color='#d62728')

# (b) MAE 曲线
ax2.plot(results['noise_e'], results['mae'], 'D-', color='#2ca02c',
         linewidth=2, markersize=8)
ax2.set_xlabel('Noise Level e', fontsize=12)
ax2.set_ylabel('MAE', fontsize=12)
ax2.set_title('(b) Denoising Error (MAE)', fontsize=13)
ax2.grid(True, alpha=0.3)

fig.suptitle(f'Seismic Denoising Performance Across Noise Levels\n'
             f'(cf. Cheng et al. 2024, Figure 7)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
out_png = f'eval_{args.tag}.png'
plt.savefig(out_png, dpi=200)
plt.close()

# 保存 JSON
out_json = f'eval_{args.tag}.json'
with open(out_json, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n[Save] {out_png}")
print(f"[Save] {out_json}")
print("[Done]")
