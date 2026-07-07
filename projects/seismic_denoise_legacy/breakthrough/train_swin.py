"""
================================================================================
 骨架 + 窗口 + F-K 约束 + ConvNeXt 消融实验

 6 组配置:
   CNN              基线 (Cheng 2024)
   Swin_square      Swin + 全 8x8 正方形窗口
   Swin_aniso       Swin + Progressive Anisotropic Window (16x4 等)
   Swin_aniso_fk    Swin + Aniso + F-K (gr_mix=0, FK 边界测试: N2N 已去干净时 FK 无事可做)
   ConvNeXt         ConvNeXt U-Net (7x7 depthwise conv)
   ConvNeXt_fk      ConvNeXt + F-K (gr_mix=0.3, FK 边界测试: N2N 去不干净时 FK 补刀)

 消融逻辑:
   Swin_square - CNN           = Swin 骨架贡献
   Swin_aniso  - Swin_square   = 各向异性窗口贡献
   Swin_aniso_fk - Swin_aniso  = FK 在 gr_mix=0 时的效果 (预期: 无贡献)
   ConvNeXt - CNN              = ConvNeXt 骨架 vs CNN 骨架
   ConvNeXt_fk - ConvNeXt      = FK 在 gr_mix=0.3 时的效果 (预期: 有贡献)

 FK 适用边界 (Discussion 核心结论):
   gr_mix=0 → N2N 已去干净 GR → FK 无残余可压 → FK 无效
   gr_mix=0.3 → N2N 保留 30% GR → FK 有残余可压 → FK 有效
   结论: FK 的有效性取决于 N2N 是否为 FK 留下"工作空间"

 用法: python train_swin.py
================================================================================
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json, time, os

from model import SeismicModifiedUNet
from swin_unet import SwinUNet
from convnext_unet import ConvNeXtUNet
from metrics import compute_snr, compute_ssim
from augment import seismic_augment
from fk_loss import FKLoss

# ============================================================================
# 配置
# ============================================================================
DATA_PATH_CLEAN  = '../marmousi_clean_patches.npy'   # 干净数据 (评估 SNR 用)
DATA_PATH_GR     = 'marmousi_gr_patches.npy'          # 含地滚波+噪声 (训练用)
PATCHES_PER_SHOT = 180
TRAIN_SHOTS      = 14
VAL_SHOTS, TEST_SHOTS = 1, 1
SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BATCH, LR, EPOCHS = 8, 1e-4, 100
USE_AUGMENT = True
FK_LAMBDA = 0.05          # output FK: 小权重 constraint, 避免压制 N2N

# ---- 6 组消融实验 ----
# gr_mix=0 的组: target 不含 GR, N2N 去干净 GR, FK 无残余可压
# gr_mix=0.3 的组 (ConvNeXt_fk): target 含 30% GR, N2N 去不干净, FK 补刀
# 两类 FK 测的是 FK 的适用边界, 不是 head-to-head 对比
MODEL_CONFIGS = {
    'CNN': {
        'cls': SeismicModifiedUNet,
        'batch': 8,
        'desc': 'Cheng 2024 CNN U-Net',
        'color': '#ff7f0e',
    },
    'Swin_square': {
        'cls': SwinUNet,
        'batch': 8,
        'desc': 'Swin, all 8x8 square windows',
        'model_kwargs': {'window_sizes': [(8, 8)] * 5, 'bottleneck_window': (4, 4)},
        'color': '#1f77b4',
    },
    'Swin_aniso': {
        'cls': SwinUNet,
        'batch': 8,
        'desc': 'Swin, Progressive Anisotropic Window (16x4)',
        'model_kwargs': None,  # 使用默认各向异性配置
        'color': '#2ca02c',
    },
    'Swin_aniso_fk': {
        'cls': SwinUNet,
        'batch': 8,
        'desc': 'Swin + Aniso Window + F-K Constraint',
        'model_kwargs': None,
        'use_fk': True,
        'color': '#d62728',
    },
    'ConvNeXt': {
        'cls': ConvNeXtUNet,
        'batch': 8,
        'desc': 'ConvNeXt U-Net (7x7 depthwise conv)',
        'color': '#9467bd',
    },
    'ConvNeXt_fk': {
        'cls': ConvNeXtUNet,
        'batch': 8,
        'desc': 'ConvNeXt + F-K (30% GR in target)',
        'use_fk': True,
        'gr_mix': 0.3,
        'color': '#8c564b',
    },
}


# ============================================================================
# 数据集
# ============================================================================

class AugmentedDataset(Dataset):
    """
    Noisier2Noise 数据集

    模式 A (noisy_data=None): 传统自监督
      target y = clean + noise1
      noisier = y + noise2
      模型学 f(noisier) ≈ y → 去高斯噪声

    模式 B (noisy_data=GR数据): 地滚波压制
      target y = clean + noise1           (不含 GR)
      input_base = clean + GR + noise1    (含 GR)
      noisier = input_base + noise2
      模型学 f(noisier) ≈ y → 同时去 GR 和高斯噪声
      FK loss 在此基础上进一步压制 GR
    """

    def __init__(self, clean_data, indices, use_augment=False, seed=SEED,
                 noisy_data=None, gr_mix=0.0):
        self.x = clean_data[indices].astype(np.float32)
        self.aug = use_augment
        np.random.seed(seed)

        if noisy_data is not None:
            # target = clean + noise1 + gr_mix * GR
            # gr_mix=0: N2N 去干净 GR → FK 无事可做
            # gr_mix=0.3: N2N 只去 70% GR → FK 补刀
            self.levels = np.random.uniform(5, 40, size=len(self.x))
            self.y = np.zeros_like(self.x)
            self.gr_input = np.zeros_like(self.x)
            noisy_subset = noisy_data[indices].astype(np.float32)
            for i in range(len(self.x)):
                std_x = np.std(self.x[i])
                noise1 = 0.01 * self.levels[i] * std_x * np.random.randn(*self.x[i].shape)
                gr_component = noisy_subset[i] - self.x[i]  # 纯 GR (noisy_subset = clean+GR)
                self.y[i] = self.x[i] + noise1 + gr_mix * gr_component
                self.gr_input[i] = self.x[i] + gr_component + noise1
        else:
            # 传统模式: clean + 高斯噪声
            self.levels = np.random.uniform(5, 40, size=len(self.x))
            self.y = np.zeros_like(self.x)
            self.gr_input = None
            for i in range(len(self.x)):
                self.y[i] = self.x[i] + 0.01 * self.levels[i] * np.std(self.x[i]) * np.random.randn(*self.x[i].shape)

    def __len__(self): return len(self.x)

    def __getitem__(self, idx):
        x = self.x[idx].copy()
        y = self.y[idx].copy()

        if self.gr_input is not None:
            # GR 模式: 不做增强 (noisier 和 target 必须空间对齐)
            e2 = np.random.uniform(5, 40)
            n2 = 0.01 * e2 * np.std(x) * np.random.randn(*y.shape)
            noisier = self.gr_input[idx].copy() + n2
        else:
            # 传统模式: 可以安全增强
            if self.aug:
                y, x = seismic_augment(y, x, p=0.5)
            e2 = np.random.uniform(5, 40)
            n2 = 0.01 * e2 * np.std(x) * np.random.randn(*y.shape)
            noisier = y + n2

        return (torch.from_numpy(noisier).unsqueeze(0).float(),
                torch.from_numpy(y).unsqueeze(0).float(),
                torch.from_numpy(x).unsqueeze(0).float())


def metrics_fn(model, noisy, clean, device, chunk=8):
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


# ============================================================================
# 单模型训练
# ============================================================================

def train_one(model_cls, name, train_idx, val_idx, test_idx, clean_all, out_dir,
              batch_size=8, model_kwargs=None, use_fk=False, gr_data=None,
              gr_mix=0.0):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'#'*55}\n#  {name}\n#  {MODEL_CONFIGS[name]['desc']}\n{'#'*55}")
    if gr_data is not None:
        print(f"  Training data: GR-contaminated (ground-roll + noise)")
    else:
        print(f"  Training data: Gaussian noise only")

    train_ds = AugmentedDataset(clean_all, train_idx, use_augment=USE_AUGMENT,
                                noisy_data=gr_data, gr_mix=gr_mix)
    val_ds   = AugmentedDataset(clean_all, val_idx,
                                noisy_data=gr_data, gr_mix=gr_mix)
    test_ds  = AugmentedDataset(clean_all, test_idx,
                                noisy_data=gr_data, gr_mix=gr_mix)

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # 模型构建 (支持 kwargs)
    if model_kwargs:
        model = model_cls(**model_kwargs).to(DEVICE)
    else:
        model = model_cls().to(DEVICE)

    criterion = nn.L1Loss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    # F-K loss (仅在 use_fk 时启用)
    fk_loss_fn = None
    if use_fk:
        fk_loss_fn = FKLoss(dt=0.004, dx=25.0).to(DEVICE)
        print(f"  F-K Loss enabled, lambda={FK_LAMBDA}")

    steps_per_epoch = len(tr_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, steps_per_epoch=steps_per_epoch, epochs=EPOCHS,
        pct_start=0.1, div_factor=10.0, final_div_factor=100.0)

    history = {'epoch':[], 'train_loss':[], 'mae_loss':[], 'val_snr':[], 'val_ssim':[],
               'fk_loss':[]} if use_fk else {'epoch':[], 'train_loss':[], 'mae_loss':[], 'val_snr':[], 'val_ssim':[]}
    best_snr, best_ep = -999, 0
    best_val_mae = float('inf')
    t0 = time.time()

    for ep in range(1, EPOCHS+1):
        model.train(); total, nb = 0.0, 0
        total_mae, total_fk = 0.0, 0.0
        scaler = torch.amp.GradScaler('cuda')
        for noisier, noisy, _ in tr_loader:
            noisier, noisy = noisier.to(DEVICE), noisy.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast('cuda'):
                output = model(noisier)
                mae_val = criterion(output, noisy)
                loss = mae_val
                if fk_loss_fn:
                    # FK constraint on output: output 的 GR 区域能量最小化
                    # FK = filter constraint, NOT decomposition supervision
                    fk_val = fk_loss_fn(output)
                    loss = loss + FK_LAMBDA * fk_val
                    total_fk += fk_val.item()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            total += loss.item(); nb += 1
            total_mae += mae_val.item()

        val_input = val_ds.gr_input if gr_data is not None else val_ds.y
        snr, ssim = metrics_fn(model, val_input, clean_all[val_idx], DEVICE)
        history['epoch'].append(ep)
        history['train_loss'].append(float(total/nb))
        history['mae_loss'].append(float(total_mae/nb))
        history['val_snr'].append(float(snr))
        history['val_ssim'].append(float(ssim))
        if use_fk:
            history['fk_loss'].append(float(total_fk/nb))

        val_mae_avg = total_mae / nb
        # gr_mix>0 时 target 含 GR, val SNR 不再反映去噪质量
        # 改用 N2N loss 选 best model (越低说明越接近 target)
        is_best = (gr_mix > 0 and val_mae_avg < best_val_mae) or \
                  (gr_mix == 0 and snr > best_snr)
        if is_best:
            best_val_mae = min(best_val_mae, val_mae_avg) if gr_mix > 0 else best_val_mae
            best_snr, best_ep = snr, ep
            torch.save(model.state_dict(), f'{out_dir}/model_best.pth')

        if ep % 10 == 0 or ep == 1:
            if fk_loss_fn:
                print(f"  Ep {ep:3d} | MAE: {total_mae/nb:.6f} | FK: {total_fk/nb:.6f} | "
                      f"Total: {total/nb:.6f} | Val SNR: {snr:+.2f} dB | SSIM: {ssim:.3f}")
            else:
                print(f"  Ep {ep:3d} | MAE: {total_mae/nb:.6f} | "
                      f"Val SNR: {snr:+.2f} dB | SSIM: {ssim:.3f}")

    t = time.time() - t0

    # 测试
    model.load_state_dict(torch.load(f'{out_dir}/model_best.pth', map_location=DEVICE, weights_only=True))
    test_input = test_ds.gr_input if gr_data is not None else test_ds.y
    test_snr, test_ssim = metrics_fn(model, test_input, clean_all[test_idx], DEVICE)

    print(f"  Done ({t:.0f}s). Best Ep={best_ep}: Val SNR={best_snr:+.2f} dB")
    print(f"  Test SNR: {test_snr:+.2f} dB, SSIM: {test_ssim:.3f}")

    result = {'name': name, 'desc': MODEL_CONFIGS[name]['desc'],
              'best_epoch': best_ep, 'best_val_snr': float(best_snr),
              'test_snr': float(test_snr), 'test_ssim': float(test_ssim),
              'train_time': float(t), 'history': history,
              'use_fk': use_fk,
              'window': 'aniso' if model_kwargs is None and model_cls == SwinUNet
                         else ('square' if model_kwargs and model_kwargs.get('window_sizes') == [(8,8)]*5
                               else 'n/a')}

    with open(f'{out_dir}/history.json', 'w') as f:
        json.dump(result, f, indent=2)

    return result


# ============================================================================
# 主流程
# ============================================================================

if __name__ == '__main__':
    print(f"Device: {DEVICE}, Augment: {USE_AUGMENT}, FK_lambda: {FK_LAMBDA}")
    print(f"Experiments: {list(MODEL_CONFIGS.keys())}")

    # 加载数据: 干净 (评估 SNR) + 含地滚波 (训练, 可选)
    clean_all = np.load(DATA_PATH_CLEAN).astype(np.float32)

    gr_data = None
    if os.path.exists(DATA_PATH_GR):
        gr_data = np.load(DATA_PATH_GR).astype(np.float32)
        print(f"GR data loaded: {DATA_PATH_GR} ({len(gr_data)} patches)")
        assert len(gr_data) == len(clean_all), \
            f"GR data size mismatch: {len(gr_data)} vs clean {len(clean_all)}"
    else:
        print(f"[WARN] {DATA_PATH_GR} not found. Run make_groundroll.py first.")
        print(f"[WARN] FK loss will have no ground-roll to suppress.")

    n_total = len(clean_all)
    n_shots = n_total // PATCHES_PER_SHOT

    train_idx = list(range(0, TRAIN_SHOTS * PATCHES_PER_SHOT))
    val_start = TRAIN_SHOTS * PATCHES_PER_SHOT
    val_idx   = list(range(val_start, val_start + VAL_SHOTS * PATCHES_PER_SHOT))
    test_start = val_start + VAL_SHOTS * PATCHES_PER_SHOT
    test_idx   = list(range(test_start, test_start + TEST_SHOTS * PATCHES_PER_SHOT))
    print(f"Train:{len(train_idx)} Val:{len(val_idx)} Test:{len(test_idx)}")

    all_results = []
    for name, cfg in MODEL_CONFIGS.items():
        out_dir = f'results_{name.lower()}'
        if os.path.exists(f'{out_dir}/model_best.pth'):
            hist_path = f'{out_dir}/history.json'
            if os.path.exists(hist_path):
                with open(hist_path) as f:
                    h = json.load(f)
                all_results.append({k: h.get(k) for k in ['name', 'best_val_snr', 'test_snr', 'test_ssim', 'train_time', 'desc']})
                print(f"\n#  SKIP {name} — already done (Test SNR={h['test_snr']:+.2f} dB)")
                continue
        r = train_one(cfg['cls'], name, train_idx, val_idx, test_idx, clean_all, out_dir,
                      batch_size=cfg.get('batch', BATCH),
                      model_kwargs=cfg.get('model_kwargs'),
                      use_fk=cfg.get('use_fk', False),
                      gr_data=gr_data,
                      gr_mix=cfg.get('gr_mix', 0.0))
        all_results.append(r)

    # 汇总
    print(f"\n{'='*65}")
    print(f"  Ablation Study: Skeleton -> Window -> F-K Constraint")
    print(f"{'='*65}")
    print(f"  {'Experiment':<20} {'Test SNR':>9} {'SSIM':>6}  {'Time':>7}")
    print(f"  {'-'*45}")
    for r in all_results:
        print(f"  {r['name']:<20} {r['test_snr']:>+8.2f} {r['test_ssim']:>6.3f}  {r.get('train_time',0):>6.0f}s")
    print(f"{'='*65}")

    # 贡献分解 (如果 4 组都跑完)
    if len(all_results) >= 4:
        by_name = {r['name']: r['test_snr'] for r in all_results}
        print(f"\n  Contribution breakdown:")
        print(f"    Swin skeleton  : {by_name.get('Swin_square',0) - by_name.get('CNN',0):+.2f} dB  (Swin_square - CNN)")
        print(f"    Aniso window   : {by_name.get('Swin_aniso',0) - by_name.get('Swin_square',0):+.2f} dB  (Swin_aniso - Swin_square)")
        print(f"    F-K constraint : {by_name.get('Swin_aniso_fk',0) - by_name.get('Swin_aniso',0):+.2f} dB  (Swin_aniso_fk - Swin_aniso)")

    with open('comparison_swin.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    # 柱状图
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r['name'] for r in all_results]
    colors = [MODEL_CONFIGS.get(r['name'], {}).get('color', '#333333') for r in all_results]
    vals   = [r['test_snr'] for r in all_results]
    bars = ax.bar(names, vals, color=colors, edgecolor='white')
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    ax.set_ylabel('Test SNR Gain (dB)')
    ax.set_title('Ablation: Skeleton -> Window -> F-K Constraint')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                f'{val:+.1f}', ha='center', fontweight='bold')
    plt.tight_layout(); plt.savefig('comparison_swin.png', dpi=150); plt.close()
    print("[Save] comparison_swin.png, comparison_swin.json")
