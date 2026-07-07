"""
================================================================================
 模型评估脚本 — 加载已训练模型，计算量化指标 + 可视化对比
================================================================================

 功能：
   1. 加载训练好的模型参数
   2. 从数据集中随机抽取测试样本
   3. 按论文公式在测试样本上添加噪声
   4. 用模型对含噪数据做去噪推理
   5. 计算并打印所有评估指标（SNR/PSNR/MSE/SSIM/残差泄漏）
   6. 生成两张可视化图：
      - evaluation_result.png: 4 样本×3 行（Clean / Noisy / Denoised）横向对比
      - residual_analysis.png: 残差泄漏检查（去除的噪声中是否含信号结构）

 用法：
   python evaluate.py                                    # 评估预热模型
   python evaluate.py --model seismic_denoiser_idr.pth   # 评估 IDR 模型
   python evaluate.py -m seismic_denoiser_idr.pth -n 100 # 指定模型 + 更多样本

 前置条件：
   - seismic_denoiser_model.pth 存在（train.py 的输出）
   - marmousi_clean_patches.npy 存在（create_dataset.py 的输出）
================================================================================
"""

import numpy as np
import torch
import argparse
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，兼容无 GUI 环境
import matplotlib.pyplot as plt
from model import SeismicModifiedUNet
from metrics import evaluate_batch, print_report, compute_snr, compute_ssim


# ============================================================================
# 命令行参数
# ============================================================================

parser = argparse.ArgumentParser(
    description='Seismic Denoising Model Evaluation')
parser.add_argument('--model', '-m', type=str,
                    default='seismic_denoiser_model.pth',
                    help='Model weights file (default: seismic_denoiser_model.pth)')
parser.add_argument('--noise', '-e', type=float, default=15,
                    help='Test noise level epsilon (default: 15)')
parser.add_argument('--samples', '-n', type=int, default=50,
                    help='Number of test samples (default: 50)')
parser.add_argument('--tag', '-t', type=str, default=None,
                    help='Output filename tag, e.g. "warmup" or "idr" '
                         '(default: auto-detect from model name)')
parser.add_argument('--test-shots', type=int, default=2,
                    help='Number of test shots from end of dataset (default: 2)')
parser.add_argument('--patches-per-shot', type=int, default=180,
                    help='Patches per shot (default: 180)')
args = parser.parse_args()

# ============================================================================
# 配置参数
# ============================================================================

MODEL_PATH = args.model
DATA_PATH  = 'marmousi_clean_patches.npy'  # 干净数据集
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TEST_SEED  = 42      # 随机种子，保证每次抽取的测试样本一致
N_SAMPLES  = args.samples
NOISE_E    = args.noise

# 自动生成输出文件名前缀（避免覆盖之前的评估结果）
if args.tag:
    TAG = args.tag
elif 'idr' in MODEL_PATH.lower():
    TAG = 'idr'
else:
    TAG = 'warmup'

OUT_EVAL_PIC = f'evaluation_{TAG}.png'
OUT_RESIDUAL_PIC = f'residual_{TAG}.png'
                     # e=15 表示中等噪声水平（范围 [5, 40] 的中间偏下）
                     # 改为其他值（5, 25, 35）可以测试不同噪声强度下的表现

print(f"Device: {DEVICE}")
print(f"Model: {MODEL_PATH}")
print(f"Test noise level e = {NOISE_E}")

# ============================================================================
# 1. 加载模型
# ============================================================================

# 实例化网络结构
model = SeismicModifiedUNet().to(DEVICE)

# 加载训练好的权重参数
# weights_only=True: 安全加载模式，只允许 tensor 和基本 Python 类型
state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)

# 切换到评估模式
# 为什么需要 model.eval()？
#   本网络没有 Dropout/BatchNorm，所以 eval() 和 train() 行为相同
#   但这是良好的编程习惯——如果以后加了这些层，eval() 会自动禁用它们
model.eval()
print("[OK] Model loaded successfully")

# ============================================================================
# 2. 准备测试数据
# ============================================================================

# 加载全部干净 patch (2880, 256, 256)
clean_all = np.load(DATA_PATH).astype(np.float32)
total = len(clean_all)

# 按炮分割取测试数据（避免数据泄漏）
# 训练用前 N-2 炮，测试用最后 2 炮
total = len(clean_all)
n_shots = total // args.patches_per_shot
test_start = max(0, (n_shots - args.test_shots) * args.patches_per_shot)
test_indices_all = list(range(test_start, total))
n_available = len(test_indices_all)

np.random.seed(TEST_SEED)
if N_SAMPLES < n_available:
    chosen = np.random.choice(test_indices_all, size=N_SAMPLES, replace=False)
else:
    chosen = test_indices_all
clean_test = clean_all[chosen]
test_indices = chosen
n_test = len(clean_test)

print(f"[Data] {n_test} test samples from test shots "
      f"({n_shots - args.test_shots + 1}-{n_shots}), "
      f"{n_available} available, {total} total")

# ============================================================================
# 3. 添加噪声 + 模型推理
# ============================================================================

noisy_test = np.zeros_like(clean_test)     # 含噪输入
denoised_test = np.zeros_like(clean_test)  # 去噪输出

print("Adding noise + running inference...")

for i in range(n_test):
    x = clean_test[i]          # 干净信号 (256, 256)
    std_x = np.std(x)          # 信号标准差 σ(x)

    # ---- 按论文公式 (3) 添加噪声 ----
    # y = x + 0.01 * e * σ(x) * randn
    # 注意：测试时只用一次噪声（模拟真实观测），不用两次
    noise = 0.01 * NOISE_E * std_x * np.random.randn(*x.shape)
    noisy_test[i] = x + noise

    # ---- 模型去噪推理 ----
    # 将 numpy 转为 torch tensor，增加 batch 维和 channel 维
    # (256, 256) → (1, 1, 256, 256)
    inp = torch.from_numpy(noisy_test[i]).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # torch.no_grad() 禁用梯度计算：
    #   - 节省 GPU 显存（不需要存储中间激活值）
    #   - 加速推理（跳过反向传播准备）
    with torch.no_grad():
        out = model(inp)

    # 转回 numpy，去掉 batch 和 channel 维度
    denoised_test[i] = out.squeeze().cpu().numpy()

print(f"[Done] Inference completed for {n_test} samples")

# ============================================================================
# 4. 指标计算与报告
# ============================================================================

# 在全部测试样本上计算聚合指标
report = evaluate_batch(clean_test, noisy_test, denoised_test)

# 格式化打印评估报告（含自动诊断）
print_report(report)

# ============================================================================
# 5. 可视化 1：4 样本横向对比图
# ============================================================================

# 布局: 3 行 × 4 列
#   行 1: 干净信号 (Ground Truth)
#   行 2: 含噪输入 (Noisy, 标注去噪前 SNR)
#   行 3: 去噪输出 (Denoised, 标注去噪后 SNR + SSIM)

fig, axes = plt.subplots(3, 4, figsize=(16, 10))

for col in range(4):
    # 均匀取 4 个间隔均匀的样本，覆盖整个测试集的范围
    idx = col * (n_test // 4)

    # --- 第 1 行：干净参考 ---
    ax0 = axes[0, col]
    im0 = ax0.imshow(clean_test[idx], cmap='gray', aspect='auto',
                     vmin=-np.std(clean_test[idx])*3,
                     vmax= np.std(clean_test[idx])*3)
    ax0.set_title(f'Clean Ground Truth\n(Patch #{test_indices[idx]})', fontsize=9)
    ax0.axis('off')

    # --- 第 2 行：含噪输入 ---
    ax1 = axes[1, col]
    im1 = ax1.imshow(noisy_test[idx], cmap='gray', aspect='auto',
                     vmin=-np.std(noisy_test[idx])*3,
                     vmax= np.std(noisy_test[idx])*3)
    snr_in = compute_snr(clean_test[idx], noisy_test[idx])
    ax1.set_title(f'Noisy Input\nSNR = {snr_in:.1f} dB', fontsize=9)
    ax1.axis('off')

    # --- 第 3 行：去噪输出 ---
    ax2 = axes[2, col]
    im2 = ax2.imshow(denoised_test[idx], cmap='gray', aspect='auto',
                     vmin=-np.std(denoised_test[idx])*3,
                     vmax= np.std(denoised_test[idx])*3)
    snr_out = compute_snr(clean_test[idx], denoised_test[idx])
    ssim_val = compute_ssim(clean_test[idx], denoised_test[idx])
    ax2.set_title(f'Denoised Output\nSNR = {snr_out:.1f} dB, SSIM = {ssim_val:.3f}', fontsize=9)
    ax2.axis('off')

fig.suptitle('Seismic Denoising — Sample Comparisons (Clean / Noisy / Denoised)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_EVAL_PIC, dpi=150, bbox_inches='tight')
plt.close()
print(f"[Save] {OUT_EVAL_PIC}")

# ============================================================================
# 6. 可视化 2：残差泄漏分析
# ============================================================================

# 取中间位置的样本做详细的残差分析
mid = n_test // 2
# removed_noise = noisy - denoised：网络认为的"噪声"
noise_removed = noisy_test[mid] - denoised_test[mid]

fig2, axes2 = plt.subplots(1, 4, figsize=(18, 5))

# 子图 1: Noisy Input
axes2[0].imshow(noisy_test[mid], cmap='gray', aspect='auto')
axes2[0].set_title('Noisy Input\n(observed data)', fontsize=11)
axes2[0].axis('off')

# 子图 2: Denoised Output
axes2[1].imshow(denoised_test[mid], cmap='gray', aspect='auto')
axes2[1].set_title('Denoised Output\n(model prediction)', fontsize=11)
axes2[1].axis('off')

# 子图 3: Removed Noise（最关键！）
# 使用 RdBu（红蓝）色图：红色=正，蓝色=负，白色=零
# 理想情况：纯随机噪声——看起来像"雪花"，没有任何可辨认的结构
# 信号泄漏：能看到地层纹理的影子 → 模型误删了有效信号
im_removed = axes2[2].imshow(noise_removed, cmap='RdBu', aspect='auto')
axes2[2].set_title('Removed "Noise"\n(should look like random snow,\n'
                   'NOT show geological structures!)', fontsize=11)
axes2[2].axis('off')
plt.colorbar(im_removed, ax=axes2[2], fraction=0.046)

# 子图 4: Ground Truth（参考对比）
axes2[3].imshow(clean_test[mid], cmap='gray', aspect='auto')
axes2[3].set_title('Ground Truth\n(reference)', fontsize=11)
axes2[3].axis('off')

fig2.suptitle('Residual Analysis — Is signal energy leaking into removed noise?',
              fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_RESIDUAL_PIC, dpi=150, bbox_inches='tight')
plt.close()
print(f"[Save] {OUT_RESIDUAL_PIC}")

# ============================================================================
# 7. 保存 JSON 指标报告
# ============================================================================

OUT_JSON = f'report_{TAG}.json'
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    # 把 numpy 类型转为 Python 原生类型
    clean_report = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                    for k, v in report.items()}
    import json
    json.dump({
        'model': MODEL_PATH,
        'noise_level_e': NOISE_E,
        'n_test_samples': n_test,
        'metrics': clean_report
    }, f, indent=2, ensure_ascii=False)
print(f"[Save] {OUT_JSON}")

print("\n[Done] Evaluation complete.")
print(f"  Images: {OUT_EVAL_PIC}, {OUT_RESIDUAL_PIC}")
print(f"  Report: {OUT_JSON}")
