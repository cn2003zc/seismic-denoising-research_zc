"""
================================================================================
 Dual-Branch Training: Physics-Guided Self-Supervised Denoising
================================================================================
 训练双分支网络 (Signal + GR), 使用 FK 教师提供 GR 伪标签。

 核心损失设计 (耦合是关键, 非耦合则退化为 cascade):

   L = L_n2n + λ_gr * L_gr_teacher + λ_recon * L_recon + λ_signal_fk * L_signal_fk

 其中:
   L_n2n         = ||ŝ - (y - ĝ_sg)||_1 * (1-M)    [Signal: N2N on GR-corrected target]
   L_gr_teacher  = ||ĝ - g_teacher||_1 * M           [GR: 物理教师, 仅锥区]
   L_recon       = ||ŝ + ĝ - x||_1                   [重构约束]
   L_signal_fk   = ||FK(ŝ) * M||_1                    [Signal 在锥区应无能量]

 关键: ĝ_sg (stop-gradient) 防止 GR 分支通过 N2N loss 作弊。
 关键: M 是锥区掩膜, N2N 只在信号区 (1-M) 起作用, GR 教师只在锥区 (M) 起作用。

 消融基线 (必须跑):
   1. N2N only (CNN baseline, 已有: 7.88 dB)
   2. FK filter only (传统基线, 需新跑)
   3. FK→N2N cascade (串联基线, 审稿人必问)
   4. Dual-branch (本方法)
================================================================================
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json, time

from dual_branch_net import DualBranchUNet
from fk_teacher import FKTeacher
from metrics import compute_snr, compute_ssim
from breakthrough.train_swin import AugmentedDataset, metrics_fn, DEVICE, SEED, BATCH, LR, EPOCHS
from breakthrough.train_swin import DATA_PATH_CLEAN, DATA_PATH_GR, PATCHES_PER_SHOT
from breakthrough.train_swin import TRAIN_SHOTS, VAL_SHOTS, TEST_SHOTS

# ============================================================================
# 配置
# ============================================================================
LAMBDA_GR = 2.0       # GR 教师监督权重 (提高: ep1-10 GR_E=1e-4 太低, 未学到真实 GR 能量)
LAMBDA_RECON = 0.1    # 重构约束权重 (降低: 0.5 太强, 逼 Signal 分支吸收 GR → SigFK 暴涨, SNR 倒退)
LAMBDA_SIGNAL_FK = 0.0  # Signal 锥区惩罚: 第一轮设0; 验证核心机制后再消融
OUT_DIR = 'results_dualbranch'


# ============================================================================
# 双分支训练
# ============================================================================
def train_dualbranch(clean_all, gr_data, train_idx, val_idx, test_idx, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'#'*60}")
    print(f"#  Dual-Branch: Physics-Guided Self-Supervised Denoising")
    print(f"#  λ_gr={LAMBDA_GR}, λ_recon={LAMBDA_RECON}, λ_signal_fk={LAMBDA_SIGNAL_FK}")
    print(f"{'#'*60}")

    # --- 数据 ---
    train_ds = AugmentedDataset(clean_all, train_idx, noisy_data=gr_data, gr_mix=0.0)
    val_ds   = AugmentedDataset(clean_all, val_idx, noisy_data=gr_data, gr_mix=0.0)
    test_ds  = AugmentedDataset(clean_all, test_idx, noisy_data=gr_data, gr_mix=0.0)
    tr_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)

    # --- 模型 ---
    model = DualBranchUNet(base_ch=48).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")

    # --- FK 教师 ---
    fk_teacher = FKTeacher(dt=0.004, dx=25.0, h=256, w=256).to(DEVICE)
    teacher_mask = fk_teacher.fk_mask  # [n_freq, w], 锥区=1, 信号区=0

    # --- 优化器 ---
    criterion = nn.L1Loss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, steps_per_epoch=len(tr_loader), epochs=EPOCHS,
        pct_start=0.1, div_factor=10.0, final_div_factor=100.0)

    # --- 训练循环 ---
    history = {'epoch': [], 'train_loss': [], 'loss_n2n': [], 'loss_gr': [],
               'loss_recon': [], 'loss_sig_fk': [], 'val_snr': [], 'val_ssim': [],
               'gr_branch_energy': [], 'gr_teacher_match': []}
    best_snr, best_ep = -999, 0
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        model.train()
        total, total_n2n, total_gr, total_recon, total_sig_fk = 0.0, 0.0, 0.0, 0.0, 0.0
        total_gr_energy, total_gr_match = 0.0, 0.0
        nb = 0
        scaler = torch.amp.GradScaler('cuda')

        for noisier, noisy, _ in tr_loader:
            noisier = noisier.to(DEVICE)  # 含 GR + noise2 的输入
            noisy = noisy.to(DEVICE)      # N2N target (clean + noise1, 不含 GR)

            # FK 教师生成 GR 伪标签
            with torch.no_grad():
                g_teacher = fk_teacher(noisier)  # [B,1,H,W]

            # 双分支前向
            s_hat, g_hat = model(noisier)

            # --- 损失计算 ---
            # 1. N2N loss: Signal 分支直接学 N2N 目标 y (不含 GR)
            #    y = clean + noise1, 已不含 GR, 无需再清洗
            #    GR 的去除由 ĝ 分支显式建模 + 重构约束耦合实现
            loss_n2n = criterion(s_hat, noisy)

            # 2. GR 教师监督: GR 分支在锥区学习 FK 教师输出
            loss_gr = criterion(g_hat, g_teacher)

            # 3. 重构约束: ŝ + ĝ ≈ noisier (输入)
            #    这是双分支的核心耦合:
            #    - ĝ 学教师 (FK GR), 同时通过重构吸收 noise2 (ŝ 去掉的部分)
            #    - ŝ 学 N2N 目标 y (去 GR + noise2), 重构约束让它不保留 GR
            #    联合训练 vs cascade 的区别: ĝ 在 N2N 目标约束下可自适应调整
            loss_recon = criterion(s_hat + g_hat, noisier)

            # 4. Signal 锥区惩罚: ŝ 在锥区应无能量
            #    (轻量约束, 防止信号泄漏到 GR 分支)
            S_fk = torch.fft.fft(torch.fft.rfft(s_hat.squeeze(1), dim=-2), dim=-1)
            loss_sig_fk = torch.mean(torch.abs(S_fk * teacher_mask.unsqueeze(0)))

            # 总损失
            loss = (loss_n2n
                    + LAMBDA_GR * loss_gr
                    + LAMBDA_RECON * loss_recon
                    + LAMBDA_SIGNAL_FK * loss_sig_fk)

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            # 记录
            total += loss.item(); nb += 1
            total_n2n += loss_n2n.item()
            total_gr += loss_gr.item()
            total_recon += loss_recon.item()
            total_sig_fk += loss_sig_fk.item()
            total_gr_energy += torch.mean(g_hat ** 2).item()
            with torch.no_grad():
                total_gr_match += criterion(g_hat, g_teacher).item()

        # --- 验证 ---
        val_input = val_ds.gr_input if val_ds.gr_input is not None else val_ds.y
        # 双分支: 推理用 s_hat
        snr, ssim = metrics_fn_dual(model, val_input, clean_all[val_idx], DEVICE)
        history['epoch'].append(ep)
        history['train_loss'].append(total / nb)
        history['loss_n2n'].append(total_n2n / nb)
        history['loss_gr'].append(total_gr / nb)
        history['loss_recon'].append(total_recon / nb)
        history['loss_sig_fk'].append(total_sig_fk / nb)
        history['val_snr'].append(snr)
        history['val_ssim'].append(ssim)
        history['gr_branch_energy'].append(total_gr_energy / nb)
        history['gr_teacher_match'].append(total_gr_match / nb)

        if snr > best_snr:
            best_snr, best_ep = snr, ep
            torch.save(model.state_dict(), f'{out_dir}/model_best.pth')

        if ep % 5 == 0 or ep == 1:
            print(f"  Ep {ep:3d} | N2N: {total_n2n/nb:.5f} | GR: {total_gr/nb:.5f} | "
                  f"Recon: {total_recon/nb:.5f} | SigFK: {total_sig_fk/nb:.6f} | "
                  f"Val SNR: {snr:+.2f} dB | SSIM: {ssim:.3f} | "
                  f"GR_E: {total_gr_energy/nb:.5f}")

    t = time.time() - t0

    # --- 测试 ---
    model.load_state_dict(torch.load(f'{out_dir}/model_best.pth', map_location=DEVICE, weights_only=True))
    test_input = test_ds.gr_input if test_ds.gr_input is not None else test_ds.y
    test_snr, test_ssim = metrics_fn_dual(model, test_input, clean_all[test_idx], DEVICE)

    print(f"\n  Done ({t:.0f}s). Best Ep={best_ep}: Val SNR={best_snr:+.2f} dB")
    print(f"  Test SNR: {test_snr:+.2f} dB, SSIM: {test_ssim:.3f}")

    result = {
        'name': 'DualBranch',
        'desc': 'Physics-Guided Dual-Branch (FK Teacher + N2N)',
        'best_epoch': best_ep,
        'best_val_snr': float(best_snr),
        'test_snr': float(test_snr),
        'test_ssim': float(test_ssim),
        'train_time': float(t),
        'params': n_params,
        'lambdas': {'gr': LAMBDA_GR, 'recon': LAMBDA_RECON, 'signal_fk': LAMBDA_SIGNAL_FK},
        'history': history,
    }
    with open(f'{out_dir}/history.json', 'w') as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: {out_dir}/history.json")
    return result


# ============================================================================
# 双分支评估
# ============================================================================
def metrics_fn_dual(model, noisy, clean, device, chunk=8):
    """双分支评估: 用 s_hat 作为去噪输出"""
    model.eval()
    n = len(noisy)
    sg, ss = np.zeros(n), np.zeros(n)
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            inp = torch.from_numpy(noisy[s:e]).unsqueeze(1).float().to(device)
            s_hat, _ = model(inp)
            out = s_hat.squeeze(1).cpu().numpy()
            for j in range(e - s):
                sg[s + j] = compute_snr(clean[s + j], out[j]) - compute_snr(clean[s + j], noisy[s + j])
                ss[s + j] = compute_ssim(clean[s + j], out[j])
    return float(np.mean(sg)), float(np.mean(ss))


# ============================================================================
# FK 滤波基线 (传统方法)
# ============================================================================
def fk_filter_baseline(noisy, clean, dt=0.004, dx=25.0):
    """FK 滤波基线: 直接用 FK 教师分离, signal = input - GR"""
    teacher = FKTeacher(dt=dt, dx=dx, h=noisy.shape[1], w=noisy.shape[2])
    snrs, ssims = [], []
    for i in range(len(noisy)):
        x = torch.from_numpy(noisy[i:i+1]).unsqueeze(1).float()
        with torch.no_grad():
            g = teacher(x).squeeze().numpy()
        denoised = noisy[i] - g
        snrs.append(compute_snr(clean[i], denoised) - compute_snr(clean[i], noisy[i]))
        ssims.append(compute_ssim(clean[i], denoised))
    return float(np.mean(snrs)), float(np.mean(ssims))


# ============================================================================
# FK→N2N Cascade 基线 (审稿人必问)
# ============================================================================
def fk_n2n_cascade_unfair(model_path, noisy, clean, device, dt=0.004, dx=25.0):
    """
    Unfair cascade: FK 滤波 → 原始 N2N 模型 (未经 FK 预处理训练)
    存在分布偏移: N2N 训练时输入含 GR, 推理时输入不含 GR
    作用: 下界参考, 说明 naive cascade 因分布偏移而受损
    """
    from model import SeismicModifiedUNet
    n2n_model = SeismicModifiedUNet().to(device)
    n2n_model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    n2n_model.eval()

    teacher = FKTeacher(dt=dt, dx=dx, h=noisy.shape[1], w=noisy.shape[2])
    snrs, ssims = [], []
    with torch.no_grad():
        for i in range(len(noisy)):
            x = torch.from_numpy(noisy[i:i+1]).unsqueeze(1).float().to(device)
            g = teacher(x)
            fk_denoised = x - g
            n2n_out = n2n_model(fk_denoised).squeeze().cpu().numpy()
            snrs.append(compute_snr(clean[i], n2n_out) - compute_snr(clean[i], noisy[i]))
            ssims.append(compute_ssim(clean[i], n2n_out))
    return float(np.mean(snrs)), float(np.mean(ssims))


def fk_n2n_cascade_fair(clean_all, gr_data, train_idx, val_idx, test_idx,
                        device, dt=0.004, dx=25.0, epochs=100):
    """
    Fair cascade: 在 FK 预处理后的数据上重新训练 N2N, 消除分布偏移。
    这是审稿人能接受的公正 cascade 基线。

    流程:
      1. 对所有数据做 FK 滤波 (去 GR): x_fk = x - g_teacher(x)
      2. 在 x_fk 上训练 N2N (自监督, 去随机噪声)
      3. 测试: test_data → FK 滤波 → N2N 去噪
    """
    from model import SeismicModifiedUNet

    print("  [Fair Cascade] FK 预处理全部数据...")
    teacher = FKTeacher(dt=dt, dx=dx, h=256, w=256).to(device)

    # FK 预处理: 从含 GR 数据中去除 GR
    fk_denoised_all = np.zeros_like(clean_all)
    gr_input_all = np.zeros_like(clean_all)
    for i in range(len(clean_all)):
        gr_component = gr_data[i] - clean_all[i]  # 纯 GR
        gr_input_all[i] = clean_all[i] + gr_component  # 含 GR 的输入
        x = torch.from_numpy(gr_input_all[i:i+1]).unsqueeze(1).float().to(device)
        with torch.no_grad():
            g = teacher(x).squeeze().cpu().numpy()
        fk_denoised_all[i] = gr_input_all[i] - g  # FK 去 GR 后

    # 在 FK 预处理数据上构建 N2N 数据集 (不含 GR)
    train_ds = AugmentedDataset(fk_denoised_all[train_idx], train_idx,
                                use_augment=True, noisy_data=None, gr_mix=0.0)
    val_ds = AugmentedDataset(fk_denoised_all[val_idx], val_idx, noisy_data=None, gr_mix=0.0)
    test_ds_fk = AugmentedDataset(fk_denoised_all[test_idx], test_idx, noisy_data=None, gr_mix=0.0)
    tr_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)

    model = SeismicModifiedUNet().to(device)
    criterion = nn.L1Loss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, steps_per_epoch=len(tr_loader), epochs=epochs,
        pct_start=0.1, div_factor=10.0, final_div_factor=100.0)

    best_snr, best_ep = -999, 0
    for ep in range(1, epochs + 1):
        model.train()
        for noisier, noisy, _ in tr_loader:
            noisier, noisy = noisier.to(device), noisy.to(device)
            opt.zero_grad()
            with torch.amp.autocast('cuda'):
                out = model(noisier)
                loss = criterion(out, noisy)
            scaler = torch.amp.GradScaler('cuda')
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

        # 验证: SNR gain 相对 FK 预处理后的含噪数据
        snr, ssim = metrics_fn(model, val_ds.y, fk_denoised_all[val_idx], device)
        if snr > best_snr:
            best_snr, best_ep = snr, ep
            torch.save(model.state_dict(), 'results_cascade_fair/model_best.pth')
        if ep % 20 == 0 or ep == 1:
            print(f"    Fair Cascade Ep {ep:3d} | Val SNR (vs FK-denoised): {snr:+.2f} dB")

    # 测试: SNR gain 相对原始含 GR 输入 (与所有基线对齐)
    model.load_state_dict(torch.load('results_cascade_fair/model_best.pth',
                                     map_location=device, weights_only=True))
    # N2N 输出 vs clean, 减去原始含GR输入 vs clean 的 SNR
    from metrics import compute_snr, compute_ssim as np_ssim
    snrs, ssims = [], []
    model.eval()
    with torch.no_grad():
        for j in range(len(test_idx)):
            # N2N 输入: FK 预处理后的测试数据 (含 noise1, 不含 GR)
            n2n_input = torch.from_numpy(test_ds_fk.y[j:j+1]).unsqueeze(1).float().to(device)
            n2n_out = model(n2n_input).squeeze().cpu().numpy()
            clean_ref = clean_all[test_idx][j]
            orig_noisy = gr_input_all[test_idx][j]  # 原始含 GR 输入
            # SNR gain = SNR(clean, n2n_out) - SNR(clean, orig_noisy)
            snr_after = compute_snr(clean_ref, n2n_out)
            snr_before = compute_snr(clean_ref, orig_noisy)
            snrs.append(snr_after - snr_before)
            ssims.append(np_ssim(clean_ref, n2n_out))
    snr_gain = float(np.mean(snrs))
    test_ssim = float(np.mean(ssims))

    print(f"    Fair Cascade done. Best Ep={best_ep}, Test SNR gain={snr_gain:+.2f} dB")
    return snr_gain, test_ssim


# ============================================================================
# 主流程
# ============================================================================
if __name__ == '__main__':
    print(f"Device: {DEVICE}")
    print(f"Config: λ_gr={LAMBDA_GR}, λ_recon={LAMBDA_RECON}, λ_signal_fk={LAMBDA_SIGNAL_FK}")

    # 加载数据
    clean_all = np.load(DATA_PATH_CLEAN).astype(np.float32)
    gr_data = np.load(DATA_PATH_GR).astype(np.float32)
    print(f"Clean: {len(clean_all)} patches, GR: {len(gr_data)} patches")

    # 数据划分 (与 train_swin.py 一致)
    train_idx = list(range(0, TRAIN_SHOTS * PATCHES_PER_SHOT))
    val_start = TRAIN_SHOTS * PATCHES_PER_SHOT
    val_idx = list(range(val_start, val_start + VAL_SHOTS * PATCHES_PER_SHOT))
    test_start = val_start + VAL_SHOTS * PATCHES_PER_SHOT
    test_idx = list(range(test_start, test_start + TEST_SHOTS * PATCHES_PER_SHOT))
    print(f"Train:{len(train_idx)} Val:{len(val_idx)} Test:{len(test_idx)}")

    # --- 1. 双分支训练 ---
    result_dual = train_dualbranch(clean_all, gr_data, train_idx, val_idx, test_idx, OUT_DIR)

    # --- 2. FK 滤波基线 ---
    print(f"\n{'#'*60}\n#  FK Filter Baseline\n{'#'*60}")
    test_ds = AugmentedDataset(clean_all, test_idx, noisy_data=gr_data, gr_mix=0.0)
    test_input = test_ds.gr_input
    fk_snr, fk_ssim = fk_filter_baseline(test_input, clean_all[test_idx])
    print(f"  FK Filter: SNR={fk_snr:+.2f} dB, SSIM={fk_ssim:.3f}")

    # --- 3. FK→N2N Cascade 基线 (两版) ---
    print(f"\n{'#'*60}\n#  FK→N2N Cascade Baselines\n{'#'*60}")

    # 3a. Unfair cascade (快, 有分布偏移, 下界参考)
    cascade_unfair_snr, cascade_unfair_ssim = -999, 0
    cnn_model_path = '../results_cnn/model_best.pth'
    if os.path.exists(cnn_model_path):
        cascade_unfair_snr, cascade_unfair_ssim = fk_n2n_cascade_unfair(
            cnn_model_path, test_input, clean_all[test_idx], DEVICE)
        print(f"  FK→N2N Cascade (unfair): SNR={cascade_unfair_snr:+.2f} dB, SSIM={cascade_unfair_ssim:.3f}")
    else:
        print(f"  [SKIP] CNN model not found at {cnn_model_path}")

    # 3b. Fair cascade (慢, 无分布偏移, 审稿人能接受)
    os.makedirs('results_cascade_fair', exist_ok=True)
    cascade_fair_snr, cascade_fair_ssim = fk_n2n_cascade_fair(
        clean_all, gr_data, train_idx, val_idx, test_idx, DEVICE)
    print(f"  FK→N2N Cascade (fair):   SNR={cascade_fair_snr:+.2f} dB, SSIM={cascade_fair_ssim:.3f}")

    # --- 汇总 ---
    print(f"\n{'='*65}")
    print(f"  Comparison: N2N / FK Filter / Cascade / Dual-Branch")
    print(f"{'='*65}")
    print(f"  {'Method':<30} {'Test SNR':>9} {'SSIM':>6}")
    print(f"  {'-'*47}")
    print(f"  {'CNN N2N (baseline)':<30} {7.88:>+8.2f} {0.449:>6.3f}")
    print(f"  {'FK Filter':<30} {fk_snr:>+8.2f} {fk_ssim:>6.3f}")
    if cascade_unfair_snr > -999:
        print(f"  {'FK→N2N Cascade (unfair)':<30} {cascade_unfair_snr:>+8.2f} {cascade_unfair_ssim:>6.3f}")
    print(f"  {'FK→N2N Cascade (fair)':<30} {cascade_fair_snr:>+8.2f} {cascade_fair_ssim:>6.3f}")
    print(f"  {'Dual-Branch (ours)':<30} {result_dual['test_snr']:>+8.2f} {result_dual['test_ssim']:>6.3f}")
    print(f"{'='*65}")

    # --- 可视化训练曲线 ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    h = result_dual['history']
    eps = h['epoch']

    axes[0, 0].plot(eps, h['val_snr'], 'b-', label='Val SNR')
    axes[0, 0].axhline(y=7.88, color='r', linestyle='--', label='CNN N2N (7.88)')
    axes[0, 0].axhline(y=8.08, color='g', linestyle='--', label='Swin N2N (8.08)')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('SNR Gain (dB)')
    axes[0, 0].set_title('Validation SNR')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(eps, h['val_ssim'], 'b-', label='Val SSIM')
    axes[0, 1].axhline(y=0.449, color='r', linestyle='--', label='CNN (0.449)')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('SSIM')
    axes[0, 1].set_title('Validation SSIM')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(eps, h['loss_n2n'], 'b-', label='N2N Loss')
    axes[1, 0].plot(eps, h['loss_gr'], 'r-', label='GR Teacher Loss')
    axes[1, 0].plot(eps, h['loss_recon'], 'g-', label='Recon Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Training Losses')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')

    axes[1, 1].plot(eps, h['gr_branch_energy'], 'm-', label='GR Branch Energy')
    axes[1, 1].plot(eps, h['gr_teacher_match'], 'c-', label='GR-Teacher L1')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].set_title('GR Branch Convergence')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('Dual-Branch Training: Physics-Guided Self-Supervised Denoising',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/training_curves.png', dpi=200)
    plt.close()
    print(f"\n  Saved: {OUT_DIR}/training_curves.png")
