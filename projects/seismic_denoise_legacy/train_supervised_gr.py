"""
================================================================================
 阶段 0: GR 任务的监督上界 (Supervised Upper Bound for Ground Roll)
================================================================================
 目的: 回答"GR 任务的 SSL 天花板到底是多少 dB"这个根本问题。

 现状问题:
   - 现有 supervised upper bound (+5.05 dB) 是 *random noise* 任务的
   - GR 任务的 SSL (N2N) 峰值 +8.0 dB
   - 二者噪声类型/SNR 基准不同, 不可直接比较
   - 若不补 GR 监督上界, 所有"SSL 遇到天花板"的结论都是空中楼阁

 本脚本:
   input  = clean + GR + noise1   (含地滚波 + 随机噪声的真实观测)
   target = clean                  (干净标签 — 监督信号)
   模型学 f(input) -> clean, 同时去 GR 和高斯噪声 = GR 任务的理论上界

 严格对齐 (与 train_swin.py / N2N 实验一致):
   batch=8, lr=1e-4, 100ep, 14/1/1 shot split, seed=42
   noise1 生成方式与 AugmentedDataset 完全一致 (固定 seed, uniform 5-40)

 判读标准:
   - 若 GR 监督上界 < +10 dB -> SSL 的 +8 dB 已逼近极限, 创新空间小
   - 若 GR 监督上界 > +12 dB -> 有充足空间, 值得继续做范式创新
   - 与 random noise 上界 (+5.05) 的差距 = GR 任务的额外难度

 用法: python train_supervised_gr.py
================================================================================
"""

import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json, os, time

from model import SeismicModifiedUNet
from metrics import compute_snr, compute_ssim

# ============================================================================
# 配置 (严格对齐 N2N 实验)
# ============================================================================
DATA_PATH_CLEAN = 'marmousi_clean_patches.npy'
DATA_PATH_GR    = 'breakthrough/marmousi_gr_patches.npy'   # clean + GR (无随机噪声)
PATCHES_PER_SHOT = 180
TRAIN_SHOTS, VAL_SHOTS, TEST_SHOTS = 14, 1, 1
BATCH, LR, EPOCHS, SEED = 8, 1e-4, 100, 42   # batch=8 对齐 project_memory 硬约束
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

OUT_MODEL = 'model_supervised_gr.pth'
OUT_HIST  = 'supervised_gr_history.json'
OUT_FIG   = 'supervised_gr_training.png'


# ============================================================================
# 数据集
# ============================================================================
class SupervisedGRDataset(Dataset):
    """
    监督学习数据集 (GR 任务)

    input  = clean + GR + noise1   (含地滚波 + 随机噪声)
    target = clean                  (干净标签)

    noise1 生成与 AugmentedDataset (train_swin.py) 完全一致:
      np.random.seed(seed)
      levels = uniform(5, 40, size=n)
      noise1 = 0.01 * level * std(clean) * randn
    保证与 N2N 实验的输入分布严格可比。

    注意: gr_data 已是 clean + GR (make_groundroll.py 输出, 不含随机噪声)。
    故 input = gr_data[idx] + noise1 = clean + GR + noise1。
    """

    def __init__(self, clean_data, gr_data, indices, seed=SEED):
        self.clean = clean_data[indices].astype(np.float32)
        self.gr    = gr_data[indices].astype(np.float32)   # clean + GR
        n = len(self.clean)

        # 固定 noise1 (与 AugmentedDataset 一致, 保证可复现 + 可比)
        np.random.seed(seed)
        self.levels = np.random.uniform(5, 40, size=n)
        self.input = np.zeros_like(self.clean)
        for i in range(n):
            std_x = np.std(self.clean[i])
            noise1 = 0.01 * self.levels[i] * std_x * np.random.randn(*self.clean[i].shape)
            self.input[i] = self.gr[i] + noise1   # clean + GR + noise1

    def __len__(self): return len(self.clean)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.input[idx]).unsqueeze(0).float(),
                torch.from_numpy(self.clean[idx]).unsqueeze(0).float())


# ============================================================================
# 评估
# ============================================================================
def metrics_fn(model, noisy, clean, device, chunk=8):
    """计算 SNR gain 和 SSIM, chunk=8 对齐 12GB GPU 约束"""
    model.eval(); n = len(noisy)
    sg, ss = np.zeros(n), np.zeros(n)
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            inp = torch.from_numpy(noisy[s:e]).unsqueeze(1).float().to(device)
            out = model(inp).squeeze(1).cpu().numpy()
            for j in range(e - s):
                sg[s + j] = compute_snr(clean[s + j], out[j]) - compute_snr(clean[s + j], noisy[s + j])
                ss[s + j] = compute_ssim(clean[s + j], out[j])
    return float(np.mean(sg)), float(np.mean(ss))


# ============================================================================
# 主流程
# ============================================================================
if __name__ == '__main__':
    print(f"Device: {DEVICE}")
    print(f"Config: batch={BATCH}, lr={LR}, epochs={EPOCHS}, seed={SEED}")
    print(f"Task: GR Supervised Upper Bound (input=clean+GR+noise, target=clean)\n")

    # ---- 加载数据 ----
    clean_all = np.load(DATA_PATH_CLEAN).astype(np.float32)
    gr_all    = np.load(DATA_PATH_GR).astype(np.float32)
    n_total = len(clean_all)
    print(f"Clean: {n_total} patches, GR: {len(gr_all)} patches")

    # ---- 炮级分割 (与所有实验一致) ----
    train_idx = list(range(0, TRAIN_SHOTS * PATCHES_PER_SHOT))
    val_start = TRAIN_SHOTS * PATCHES_PER_SHOT
    val_idx   = list(range(val_start, val_start + VAL_SHOTS * PATCHES_PER_SHOT))
    test_start = val_start + VAL_SHOTS * PATCHES_PER_SHOT
    test_idx   = list(range(test_start, test_start + TEST_SHOTS * PATCHES_PER_SHOT))
    print(f"Split: Train={len(train_idx)} Val={len(val_idx)} Test={len(test_idx)}\n")

    train_ds = SupervisedGRDataset(clean_all, gr_all, train_idx)
    val_ds   = SupervisedGRDataset(clean_all, gr_all, val_idx)
    test_ds  = SupervisedGRDataset(clean_all, gr_all, test_idx)

    # ---- 基准: 输入本身的 SNR (clean vs 含噪输入) ----
    base_snr_val = np.mean([compute_snr(clean_all[val_idx][j], val_ds.input[j])
                            for j in range(len(val_idx))])
    base_snr_test = np.mean([compute_snr(clean_all[test_idx][j], test_ds.input[j])
                             for j in range(len(test_idx))])
    print(f"Input SNR baseline (clean vs clean+GR+noise):")
    print(f"  Val:  {base_snr_val:+.2f} dB")
    print(f"  Test: {base_snr_test:+.2f} dB")
    print(f"  (对比: random noise 任务的输入 SNR 约 +0~-2 dB; GR 任务输入 SNR 更低)\n")

    tr_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)

    # ---- 模型 ----
    model = SeismicModifiedUNet().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: SeismicModifiedUNet, params={n_params:,}")

    criterion = nn.L1Loss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    # ---- 训练 ----
    history = {'epoch': [], 'train_loss': [], 'val_snr': [], 'val_ssim': []}
    best_snr, best_ep = -999, 0
    t0 = time.time()

    print(f"\n{'='*60}")
    print(f"  Training: GR Supervised Upper Bound ({EPOCHS} epochs)")
    print(f"{'='*60}")

    for ep in range(1, EPOCHS + 1):
        model.train()
        total, nb = 0.0, 0
        for inp, tgt in tr_loader:
            inp, tgt = inp.to(DEVICE), tgt.to(DEVICE)
            opt.zero_grad()
            loss = criterion(model(inp), tgt)
            loss.backward()
            opt.step()
            total += loss.item(); nb += 1

        snr, ssim = metrics_fn(model, val_ds.input, clean_all[val_idx], DEVICE)
        history['epoch'].append(ep)
        history['train_loss'].append(float(total / nb))
        history['val_snr'].append(float(snr))
        history['val_ssim'].append(float(ssim))

        if snr > best_snr:
            best_snr, best_ep = snr, ep
            torch.save(model.state_dict(), OUT_MODEL)

        if ep % 5 == 0 or ep == 1:
            print(f"  Ep {ep:3d} | Loss: {total/nb:.6f} | Val SNR: {snr:+.2f} dB | SSIM: {ssim:.3f}")

    t = time.time() - t0

    # ---- 测试 ----
    model.load_state_dict(torch.load(OUT_MODEL, map_location=DEVICE, weights_only=True))
    test_snr, test_ssim = metrics_fn(model, test_ds.input, clean_all[test_idx], DEVICE)

    print(f"\n{'='*60}")
    print(f"  RESULT: GR Supervised Upper Bound")
    print(f"{'='*60}")
    print(f"  Best Epoch:       {best_ep}")
    print(f"  Best Val SNR:     {best_snr:+.2f} dB")
    print(f"  Test SNR Gain:    {test_snr:+.2f} dB")
    print(f"  Test SSIM:        {test_ssim:.3f}")
    print(f"  Test Input SNR:   {base_snr_test:+.2f} dB")
    print(f"  Training time:    {t:.0f}s")
    print(f"{'='*60}")

    # ---- 关键对比 ----
    print(f"\n  [KEY COMPARISON]")
    print(f"  Random noise  supervised upper bound: +5.05 dB  (现有)")
    print(f"  GR            supervised upper bound: {test_snr:+.2f} dB  (本实验)")
    print(f"  GR            SSL (N2N CNN):           +7.88 dB  (现有)")
    print(f"  GR            SSL (N2N Swin):          +8.08 dB  (现有)")
    gap = test_snr - 8.08
    print(f"  SSL-to-Supervised gap: {gap:+.2f} dB")
    if test_snr > 12:
        print(f"  -> 上界 > 12 dB: 有充足创新空间, 继续阶段 1/2")
    elif test_snr > 10:
        print(f"  -> 上界 10-12 dB: 创新空间有限, 谨慎投入")
    else:
        print(f"  -> 上界 < 10 dB: SSL 已逼近极限, 建议转向'系统诊断'叙事")

    # ---- 保存 ----
    with open(OUT_HIST, 'w') as f:
        json.dump({
            'name': 'Supervised_GR_UpperBound',
            'desc': 'GR task supervised upper bound (input=clean+GR+noise, target=clean)',
            'best_epoch': best_ep,
            'best_val_snr': float(best_snr),
            'test_snr': float(test_snr),
            'test_ssim': float(test_ssim),
            'test_input_snr': float(base_snr_test),
            'train_time': float(t),
            'params': n_params,
            'config': {'batch': BATCH, 'lr': LR, 'epochs': EPOCHS, 'seed': SEED},
            'history': history,
        }, f, indent=2)
    print(f"\n  Saved: {OUT_MODEL}, {OUT_HIST}")

    # ---- 可视化 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['epoch'], history['train_loss'], color='#1f77b4')
    axes[0].set_title('Train Loss (MAE)'); axes[0].set_xlabel('Epoch')
    axes[0].grid(alpha=0.3)

    axes[1].plot(history['epoch'], history['val_snr'], color='#2ca02c', label='Val SNR')
    axes[1].axhline(y=8.08, color='r', linestyle='--', label='SSL N2N Swin (8.08)')
    axes[1].axhline(y=5.05, color='orange', linestyle='--', label='Random noise SupUB (5.05)')
    axes[1].axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    axes[1].set_title(f'GR Supervised Upper Bound (Test={test_snr:+.2f} dB)')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('SNR Gain (dB)')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle('Stage 0: GR Supervised Upper Bound', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=150)
    plt.close()
    print(f"  Saved: {OUT_FIG}")
    print(f"\n  Done. 判读结果后决定是否进入阶段 1/2。")
