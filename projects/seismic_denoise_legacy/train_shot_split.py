"""
================================================================================
 按炮分割 + 自监督训练脚本（预热 + IDR）
================================================================================

 与 train.py / train_idr.py 的核心区别：
   之前：所有 2880 个 patch 随机打散 → 80/20 split
         → 同一炮的 patch 可能同时出现在训练集和验证集
         → 严重数据泄漏，验证指标虚高，泛化差

   现在：按炮 (shot) 级别分割
         → 炮 1-12: 训练 (2160 patches)
         → 炮 13-14: 验证 (360 patches)
         → 炮 15-16: 测试 (360 patches)
         → 训练/验证/测试来自完全不同的炮 → 真正测试泛化能力

 数据布局回顾 (create_dataset.py 产出)：
   marmousi_clean_patches.npy, shape (2880, 256, 256)
   每个炮切 20*9=180 个 patch, 16 炮共 2880
   patch 索引 → 炮编号: shot_id = idx // 180 + 1

 训练配置 (与论文对齐)：
   预热: 30 epochs, Adam, MSE Loss, LR=1e-4
   IDR:  120 rounds, AdamW, MAE Loss, LR=3e-4

 用法:
   python train_shot_split.py
================================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os
from model import SeismicModifiedUNet
from metrics import compute_snr


# ============================================================================
# 0. 超参数
# ============================================================================

# ----- 数据分割 -----
PATCHES_PER_SHOT = 180   # 每炮切出的 patch 数 (20时间位 × 9道位)
TRAIN_SHOTS = 14          # 前 14 炮用于训练
VAL_SHOTS   = 1           # 第 15 炮用于验证
TEST_SHOTS  = 1           # 第 16 炮用于测试
DATA_PATH   = 'marmousi_clean_patches.npy'

# ----- 预热阶段 -----
WARMUP_EPOCHS = 30        # 论文值: 30
WARMUP_LR     = 1e-4
WARMUP_BATCH  = 16

# ----- IDR 阶段 -----
IDR_ROUNDS     = 120      # 论文值: 120
IDR_LR         = 3e-4
IDR_LR_DECAY   = 0.8
IDR_LR_STEPS   = [25, 50, 75]  # 衰减节点
IDR_BATCH      = 16
NOISE_RANGE    = (5, 40)  # 噪声 epsilon 范围

# ----- 通用 -----
RANDOM_SEED    = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EXP_NAME = 'run_02_full'          # 实验名称，改这里就能区分不同实验
OUT_DIR  = f'results/{EXP_NAME}'  # 输出目录

# ----- 输出文件 -----
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_WARMUP = f'{OUT_DIR}/model_warmup.pth'
MODEL_IDR    = f'{OUT_DIR}/model_idr.pth'
HIST_WARMUP  = f'{OUT_DIR}/history_warmup.json'
HIST_IDR     = f'{OUT_DIR}/history_idr.json'


# ============================================================================
# 1. 按炮分割数据
# ============================================================================

def create_shot_split(data_path, patches_per_shot, n_train_shots, n_val_shots):
    """
    按炮级别分割数据集

    原理:
      create_dataset.py 按炮 1→16 顺序处理，每炮内按 (i,j) 双层循环切块
      因此 patch 0~179 来自炮1, 180~359 来自炮2, ...

    返回:
      train_indices, val_indices, test_indices: 各自的 patch 索引列表
    """
    clean_all = np.load(data_path).astype(np.float32)
    n_total = len(clean_all)
    n_shots = n_total // patches_per_shot

    print(f"[Split] Total patches: {n_total}, Shots: {n_shots}")
    print(f"        Train: shots 1-{n_train_shots}")
    print(f"        Val:   shots {n_train_shots+1}-{n_train_shots+n_val_shots}")
    print(f"        Test:  shots {n_train_shots+n_val_shots+1}-{n_shots}")

    # 按炮分配索引
    train_indices = list(range(0, n_train_shots * patches_per_shot))
    val_indices   = list(range(n_train_shots * patches_per_shot,
                               (n_train_shots + n_val_shots) * patches_per_shot))
    test_indices  = list(range((n_train_shots + n_val_shots) * patches_per_shot,
                               n_total))

    print(f"        Train indices: {len(train_indices)} patches")
    print(f"        Val indices:   {len(val_indices)} patches")
    print(f"        Test indices:  {len(test_indices)} patches")

    return clean_all, train_indices, val_indices, test_indices


# ============================================================================
# 2. Dataset 类 — 与 dataset.py 逻辑一致但接受外部索引
# ============================================================================

class ShotSplitDataset(Dataset):
    """
    按给定索引从干净数据中取子集，动态注入噪声

    预热模式: 返回 (noisier, noisy, clean) — Noisier2Noise
    推理模式: 返回 (noisy, clean) — 用于生成伪标签
    """

    def __init__(self, clean_data, indices, mode='train', seed=RANDOM_SEED):
        self.mode = mode
        self.indices = indices
        # 只取子集的干净数据
        self.clean_subset = clean_data[indices].astype(np.float32)

        if mode == 'train':
            # 按论文公式 (3) 生成固定基础噪声 y
            np.random.seed(seed)
            self.noise_levels = np.random.uniform(5, 40, size=len(self.clean_subset))
            self.noisy_subset = np.zeros_like(self.clean_subset)
            for i in range(len(self.clean_subset)):
                x = self.clean_subset[i]
                e = self.noise_levels[i]
                std_x = np.std(x)
                noise = 0.01 * e * std_x * np.random.randn(*x.shape)
                self.noisy_subset[i] = x + noise

    def __len__(self):
        return len(self.clean_subset)

    def __getitem__(self, idx):
        x = self.clean_subset[idx]

        if self.mode == 'train':
            y = self.noisy_subset[idx]

            # 动态注入第二轮噪声 → noisier
            e_add = np.random.uniform(5, 40)
            std_x = np.std(x)
            noise_add = 0.01 * e_add * std_x * np.random.randn(*y.shape)
            noisier = y + noise_add

            return (torch.from_numpy(noisier).unsqueeze(0).float(),
                    torch.from_numpy(y).unsqueeze(0).float(),
                    torch.from_numpy(x).unsqueeze(0).float())
        else:
            # 推理模式：直接返回含噪（需要外部提供）和干净
            return (torch.from_numpy(x).unsqueeze(0).float(),)


# ============================================================================
# 3. IDR Dataset 类
# ============================================================================

class IDRShotDataset(Dataset):
    """IDR 阶段: pseudolabel + 新噪声 → pseudolabel"""

    def __init__(self, pseudolabels, noise_range=(5, 40)):
        self.pl = pseudolabels.astype(np.float32)
        self.noise_range = noise_range

    def __len__(self):
        return len(self.pl)

    def __getitem__(self, idx):
        pl = self.pl[idx]
        eps = np.random.uniform(*self.noise_range)
        noise = 0.01 * eps * np.std(pl) * np.random.randn(*pl.shape)
        inp = torch.from_numpy(pl + noise).unsqueeze(0).float()
        tgt = torch.from_numpy(pl).unsqueeze(0).float()
        return inp, tgt


# ============================================================================
# 4. 辅助函数
# ============================================================================

def get_noisy_array(dataset):
    """从 ShotSplitDataset 中提取预生成的基础含噪数据 noisy = x + n1"""
    return dataset.noisy_subset.copy()


def generate_pseudolabels(model, data_array, device, batch_size=64):
    """批量推理生成伪标签"""
    model.eval()
    n = len(data_array)
    out = np.zeros_like(data_array)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = data_array[start:end]
            inp = torch.from_numpy(batch).unsqueeze(1).float().to(device)
            out[start:end] = model(inp).squeeze(1).cpu().numpy()
    return out


# ============================================================================
# 5. 主流程
# ============================================================================

if __name__ == '__main__':
    print(f"Device: {DEVICE}\n")

    # ---- 5a. 加载 + 按炮分割 ----
    clean_all, train_idx, val_idx, test_idx = create_shot_split(
        DATA_PATH, PATCHES_PER_SHOT, TRAIN_SHOTS, VAL_SHOTS
    )

    # ---- 5b. 创建 Dataset ----
    train_ds = ShotSplitDataset(clean_all, train_idx, mode='train')
    val_ds   = ShotSplitDataset(clean_all, val_idx,   mode='train')

    train_noisy = get_noisy_array(train_ds)  # 固定含噪观测 y_train
    val_noisy   = get_noisy_array(val_ds)    # 固定含噪观测 y_val
    val_clean   = clean_all[val_idx]         # 验证集干净标签 (仅用于监控 SNR)

    train_loader = DataLoader(train_ds, batch_size=WARMUP_BATCH, shuffle=True)

    # ================================================================
    # 阶段一: 预热 (Warm-up) — 30 epochs
    # ================================================================
    print(f"\n{'='*60}")
    print(f"  Phase 1: Warm-up ({WARMUP_EPOCHS} epochs)")
    print(f"{'='*60}")

    model = SeismicModifiedUNet().to(DEVICE)
    criterion_warm = nn.L1Loss()                       # 论文用 MAE
    optimizer_warm = optim.AdamW(model.parameters(),    # 论文用 AdamW
                                 lr=WARMUP_LR, weight_decay=0.01)

    warmup_history = {'epoch': [], 'train_loss': [], 'val_snr_gain': []}
    best_val_snr = -999

    for epoch in range(1, WARMUP_EPOCHS + 1):
        # Train
        model.train()
        train_loss = 0.0
        for noisier, noisy, _ in train_loader:
            noisier, noisy = noisier.to(DEVICE), noisy.to(DEVICE)
            optimizer_warm.zero_grad()
            loss = criterion_warm(model(noisier), noisy)
            loss.backward()
            optimizer_warm.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        warmup_history['epoch'].append(epoch)
        warmup_history['train_loss'].append(float(avg_train_loss))

        # Validate SNR — chunked batch inference (safe for 4GB GPU)
        model.eval()
        n_snr = min(200, len(val_noisy))
        out_all = np.zeros((n_snr, 256, 256), dtype=np.float32)
        chunk = 32  # 每次推理 32 张，4GB 显存安全
        with torch.no_grad():
            for start in range(0, n_snr, chunk):
                end = min(start + chunk, n_snr)
                inp = torch.from_numpy(val_noisy[start:end]).unsqueeze(1).float().to(DEVICE)
                out_all[start:end] = model(inp).squeeze(1).cpu().numpy()
        snr_gains = []
        for j in range(n_snr):
            snr_gains.append(compute_snr(val_clean[j], out_all[j]) -
                             compute_snr(val_clean[j], val_noisy[j]))
        avg_snr = np.mean(snr_gains)
        warmup_history['val_snr_gain'].append(float(avg_snr))

        if avg_snr > best_val_snr:
            best_val_snr = avg_snr
            torch.save(model.state_dict(), MODEL_WARMUP)

        print(f"  Epoch {epoch:2d}/{WARMUP_EPOCHS} | "
              f"Train Loss: {avg_train_loss:.6f} | "
              f"Val SNR Gain: {avg_snr:+.2f} dB")

    print(f"\n  Warm-up done. Best Val SNR Gain: {best_val_snr:+.2f} dB")
    print(f"  Saved: {MODEL_WARMUP}")

    # 保存预热历史
    with open(HIST_WARMUP, 'w') as f:
        json.dump(warmup_history, f, indent=2)
    print(f"  Saved: {HIST_WARMUP}")

    # ================================================================
    # 阶段二: IDR 迭代数据精炼 — 120 rounds
    # ================================================================
    print(f"\n{'='*60}")
    print(f"  Phase 2: IDR ({IDR_ROUNDS} rounds)")
    print(f"{'='*60}")

    # 加载最佳预热模型
    model.load_state_dict(torch.load(MODEL_WARMUP, map_location=DEVICE, weights_only=True))

    criterion_mae = nn.L1Loss()
    optimizer_idr = optim.AdamW(model.parameters(), lr=IDR_LR, weight_decay=0.01)
    scheduler_idr = optim.lr_scheduler.MultiStepLR(
        optimizer_idr, milestones=IDR_LR_STEPS, gamma=IDR_LR_DECAY
    )

    idr_history = {'round': [], 'train_loss': [], 'val_loss': [],
                   'val_snr_gain': [], 'lr': []}
    best_val_loss_idr = float('inf')
    best_round = 0

    for rnd in range(1, IDR_ROUNDS + 1):
        # a. 生成伪标签（在原始含噪数据上推理）
        pl_train = generate_pseudolabels(model, train_noisy, DEVICE)
        pl_val   = generate_pseudolabels(model, val_noisy, DEVICE)

        # b. 构建 IDR 数据集
        idr_train_ds = IDRShotDataset(pl_train, NOISE_RANGE)
        idr_val_ds   = IDRShotDataset(pl_val, NOISE_RANGE)
        idr_train_loader = DataLoader(idr_train_ds, batch_size=IDR_BATCH, shuffle=True)
        idr_val_loader   = DataLoader(idr_val_ds, batch_size=IDR_BATCH, shuffle=False)

        # c. 训练 1 epoch
        model.train()
        train_loss = 0.0
        for inp, tgt in idr_train_loader:
            inp, tgt = inp.to(DEVICE), tgt.to(DEVICE)
            optimizer_idr.zero_grad()
            loss = criterion_mae(model(inp), tgt)
            loss.backward()
            optimizer_idr.step()
            train_loss += loss.item()
        avg_train = train_loss / len(idr_train_loader)

        # d. 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inp, tgt in idr_val_loader:
                inp, tgt = inp.to(DEVICE), tgt.to(DEVICE)
                val_loss += criterion_mae(model(inp), tgt).item()

        # 批次 SNR 计算 (每 5 轮算一次，分块推理省显存)
        if rnd % 5 == 0:
            n_snr = min(200, len(val_noisy))
            out_all = np.zeros((n_snr, 256, 256), dtype=np.float32)
            chunk = 32
            with torch.no_grad():
                for start in range(0, n_snr, chunk):
                    end = min(start + chunk, n_snr)
                    inp = torch.from_numpy(val_noisy[start:end]).unsqueeze(1).float().to(DEVICE)
                    out_all[start:end] = model(inp).squeeze(1).cpu().numpy()
            snr_gains = []
            for j in range(n_snr):
                snr_gains.append(compute_snr(val_clean[j], out_all[j]) -
                                 compute_snr(val_clean[j], val_noisy[j]))
            avg_snr = np.mean(snr_gains)
        else:
            avg_snr = idr_history['val_snr_gain'][-1] if idr_history['val_snr_gain'] else -999

        avg_val = val_loss / len(idr_val_loader)

        # e. 记录
        idr_history['round'].append(rnd)
        idr_history['train_loss'].append(float(avg_train))
        idr_history['val_loss'].append(float(avg_val))
        idr_history['val_snr_gain'].append(float(avg_snr))
        idr_history['lr'].append(float(optimizer_idr.param_groups[0]['lr']))

        # f. 保存最佳
        if avg_val < best_val_loss_idr:
            best_val_loss_idr = avg_val
            best_round = rnd
            torch.save(model.state_dict(), MODEL_IDR)
            saved = " [BEST]"
        else:
            saved = ""

        lr_now = optimizer_idr.param_groups[0]['lr']
        print(f"  Round {rnd:3d} | Train: {avg_train:.6f} | Val: {avg_val:.6f} | "
              f"SNR: {avg_snr:+.2f} dB | LR: {lr_now:.2e}{saved}")

        scheduler_idr.step()

    print(f"\n  IDR done. Best: Round {best_round}, Val Loss: {best_val_loss_idr:.6f}")
    print(f"  Final SNR Gain: {idr_history['val_snr_gain'][-1]:+.2f} dB")
    print(f"  Saved: {MODEL_IDR}")

    # 保存 IDR 历史
    with open(HIST_IDR, 'w') as f:
        json.dump({
            'best_round': best_round,
            'best_val_loss': float(best_val_loss_idr),
            'final_snr_gain': idr_history['val_snr_gain'][-1],
            'history': idr_history
        }, f, indent=2)
    print(f"  Saved: {HIST_IDR}")

    # ================================================================
    # 6. 绘制对比曲线
    # ================================================================

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))

    # 预热 Loss
    axes[0, 0].plot(warmup_history['epoch'], warmup_history['train_loss'], color='#1f77b4')
    axes[0, 0].set_title('Warm-up: Train Loss')
    axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('MSE')
    axes[0, 0].grid(alpha=0.3)

    # 预热 SNR
    axes[0, 1].plot(warmup_history['epoch'], warmup_history['val_snr_gain'], color='#2ca02c')
    axes[0, 1].axhline(y=0, color='red', linestyle='--', alpha=0.3)
    axes[0, 1].set_title('Warm-up: Val SNR Gain')
    axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('SNR Gain (dB)')
    axes[0, 1].grid(alpha=0.3)

    # IDR Loss
    axes[1, 0].plot(idr_history['round'], idr_history['train_loss'], label='Train', color='#1f77b4')
    axes[1, 0].plot(idr_history['round'], idr_history['val_loss'], label='Val', color='#ff7f0e')
    axes[1, 0].set_title('IDR: Train & Val Loss')
    axes[1, 0].set_xlabel('Round'); axes[1, 0].set_ylabel('MAE')
    axes[1, 0].legend(); axes[1, 0].grid(alpha=0.3)

    # IDR SNR
    axes[1, 1].plot(idr_history['round'], idr_history['val_snr_gain'], color='#2ca02c')
    axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.3)
    axes[1, 1].set_title('IDR: Val SNR Gain')
    axes[1, 1].set_xlabel('Round'); axes[1, 1].set_ylabel('SNR Gain (dB)')
    axes[1, 1].grid(alpha=0.3)

    # IDR LR
    axes[1, 2].plot(idr_history['round'], idr_history['lr'], color='#9467bd')
    axes[1, 2].set_title('IDR: Learning Rate')
    axes[1, 2].set_xlabel('Round'); axes[1, 2].set_ylabel('LR')
    axes[1, 2].grid(alpha=0.3)

    # 预热 vs IDR SNR 对比
    axes[0, 2].bar(['Warm-up', 'IDR'],
                   [warmup_history['val_snr_gain'][-1],
                    idr_history['val_snr_gain'][-1]],
                   color=['#ff7f0e', '#2ca02c'])
    axes[0, 2].axhline(y=0, color='red', linestyle='--', alpha=0.3)
    axes[0, 2].set_title('SNR Gain Comparison')
    axes[0, 2].set_ylabel('SNR Gain (dB)')
    for i, v in enumerate([warmup_history['val_snr_gain'][-1],
                            idr_history['val_snr_gain'][-1]]):
        axes[0, 2].text(i, v + 0.1, f'{v:+.2f} dB', ha='center', fontweight='bold')

    plt.suptitle('Seismic Denoiser — Shot-Level Split Training',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/training_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[Save] {OUT_DIR}/training_history.png")

    print(f"\n{'='*60}")
    print(f"  All done!")
    print(f"  Warm-up model : {MODEL_WARMUP}")
    print(f"  IDR model     : {MODEL_IDR}")
    print(f"  Evaluate with : python evaluate.py -m {MODEL_IDR} -t idr_shot")
    print(f"{'='*60}")
