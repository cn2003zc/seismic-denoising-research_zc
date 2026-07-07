"""
有监督学习对比实验 (noisy → clean, 与自监督同架构)
用法: python train_supervised.py
"""
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json, os, time
from model import SeismicModifiedUNet
from metrics import compute_snr, compute_ssim

# 配置 (与自监督完全一致)
DATA_PATH = 'marmousi_clean_patches.npy'
PATCHES_PER_SHOT, TRAIN_SHOTS, VAL_SHOTS, TEST_SHOTS = 180, 14, 1, 1
BATCH, LR, EPOCHS, SEED = 16, 1e-4, 100, 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SupervisedDataset(Dataset):
    """干净→加噪→(noisy, clean) 成对"""
    def __init__(self, clean_data, indices, seed=SEED):
        self.x = clean_data[indices].astype(np.float32)
        np.random.seed(seed)
        self.levels = np.random.uniform(5, 40, size=len(self.x))
        self.y = np.zeros_like(self.x)
        for i in range(len(self.x)):
            self.y[i] = self.x[i] + 0.01 * self.levels[i] * np.std(self.x[i]) * np.random.randn(*self.x[i].shape)
    def __len__(self): return len(self.x)
    def __getitem__(self, idx):
        return (torch.from_numpy(self.y[idx]).unsqueeze(0).float(),
                torch.from_numpy(self.x[idx]).unsqueeze(0).float())

def metrics_fn(model, noisy, clean, device, chunk=32):
    model.eval(); n = len(noisy)
    sg, ss = np.zeros(n), np.zeros(n)
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s+chunk, n)
            out = model(torch.from_numpy(noisy[s:e]).unsqueeze(1).float().to(device)).squeeze(1).cpu().numpy()
            for j in range(e-s):
                sg[s+j] = compute_snr(clean[s+j], out[j]) - compute_snr(clean[s+j], noisy[s+j])
                ss[s+j] = compute_ssim(clean[s+j], out[j])
    return float(np.mean(sg)), float(np.mean(ss))

if __name__ == '__main__':
    print(f"Device: {DEVICE}")

    clean_all = np.load(DATA_PATH).astype(np.float32)
    n_total = len(clean_all)
    n_shots = n_total // PATCHES_PER_SHOT

    train_idx = list(range(0, TRAIN_SHOTS * PATCHES_PER_SHOT))
    val_start = TRAIN_SHOTS * PATCHES_PER_SHOT
    val_idx   = list(range(val_start, val_start + VAL_SHOTS * PATCHES_PER_SHOT))
    test_start = val_start + VAL_SHOTS * PATCHES_PER_SHOT
    test_idx   = list(range(test_start, test_start + TEST_SHOTS * PATCHES_PER_SHOT))

    train_ds = SupervisedDataset(clean_all, train_idx)
    val_ds   = SupervisedDataset(clean_all, val_idx)
    test_ds  = SupervisedDataset(clean_all, test_idx)

    tr_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    model = SeismicModifiedUNet().to(DEVICE)
    criterion = nn.L1Loss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    history = {'epoch':[], 'train_loss':[], 'val_snr':[]}
    best_snr, best_epoch = -999, 0
    t0 = time.time()

    for ep in range(1, EPOCHS+1):
        model.train(); total=0.0; nb=0
        for noisy, clean in tr_loader:
            noisy, clean = noisy.to(DEVICE), clean.to(DEVICE)
            opt.zero_grad()
            loss = criterion(model(noisy), clean)
            loss.backward(); opt.step()
            total += loss.item(); nb += 1

        snr, ssim = metrics_fn(model, val_ds.y, clean_all[val_idx], DEVICE)
        history['epoch'].append(ep)
        history['train_loss'].append(float(total/nb))
        history['val_snr'].append(float(snr))

        if snr > best_snr:
            best_snr, best_epoch = snr, ep
            torch.save(model.state_dict(), 'model_supervised.pth')

        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:3d} | Loss: {total/nb:.6f} | Val SNR: {snr:+.2f} dB | SSIM: {ssim:.3f}")

    print(f"\n  Done. Best: Epoch {best_epoch}, SNR={best_snr:+.2f} dB")

    # 测试集
    model.load_state_dict(torch.load('model_supervised.pth', map_location=DEVICE, weights_only=True))
    test_snr, test_ssim = metrics_fn(model, test_ds.y, clean_all[test_idx], DEVICE)
    print(f"  Test SNR Gain: {test_snr:+.2f} dB, SSIM: {test_ssim:.3f}")

    # 保存
    with open('supervised_history.json', 'w') as f:
        json.dump({'best_epoch':best_epoch,'best_val_snr':float(best_snr),
                   'test_snr':float(test_snr),'test_ssim':float(test_ssim),
                   'history':history}, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history['epoch'], history['train_loss']); ax1.set_title('Train Loss'); ax1.set_xlabel('Epoch')
    ax2.plot(history['epoch'], history['val_snr'])
    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    ax2.set_title(f'Val SNR Gain (Best={best_snr:+.1f} dB)'); ax2.set_xlabel('Epoch')
    plt.suptitle(f'Supervised Learning — {TRAIN_SHOTS}-shot Marmousi', fontweight='bold')
    plt.tight_layout(); plt.savefig('supervised_training.png', dpi=150); plt.close()
    print("[Save] model_supervised.pth, supervised_history.json, supervised_training.png")
