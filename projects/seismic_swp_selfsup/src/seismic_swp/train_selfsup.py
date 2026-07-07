"""=== Core ===
Self-supervised training entrypoint.

中文说明：
这是主实验入口，用于真实/野外道集的无标签面波压制训练。
代码只验证一个核心假设：在无 clean 标签时，mask 重建 + f-k 物理约束 + 相位/结构保护，
能否压制面波同时减少深层弱反射被误删。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader

from .baseline_models import build_model
from .data import SeismicPatchDataset
from .losses import SelfSupervisedLossConfig, SelfSupervisedSurfaceWaveLoss
from .model import SurfaceWaveRemovalNet
from .utils import (
    append_jsonl,
    autocast_context,
    count_parameters,
    make_grad_scaler,
    resolve_device,
    save_checkpoint,
    save_curve_json,
    save_json,
    set_global_seed,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Self-supervised surface-wave attenuation training.")
    # 所有实验变量都从命令行进入，并保存到 config.json，避免“跑完后不知道参数”的情况。
    parser.add_argument("--data-root", type=str, required=True, help="Directory containing .npy gathers.")
    parser.add_argument("--run-dir", type=str, required=True, help="Directory for checkpoints and logs.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-ch", type=int, default=24)
    parser.add_argument("--model-variant", choices=["full", "no_haar", "no_ssm", "plain_resunet"], default="full")
    parser.add_argument("--patch-t", type=int, default=128)
    parser.add_argument("--patch-x", type=int, default=64)
    parser.add_argument("--stride-t", type=int, default=64)
    parser.add_argument("--stride-x", type=int, default=32)
    parser.add_argument("--mask-ratio", type=float, default=0.08)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dt", type=float, default=0.004, help="Sampling interval in seconds.")
    parser.add_argument("--dx", type=float, default=10.0, help="Receiver spacing in meters.")
    # f-k 参数是物理超参数，必须根据数据采样率和面波速度范围固定后再做实验。
    parser.add_argument("--fmin", type=float, default=2.0)
    parser.add_argument("--fmax", type=float, default=18.0)
    parser.add_argument("--vmax", type=float, default=900.0, help="Max apparent velocity of ground roll mask.")
    parser.add_argument("--lambda-mask", type=float, default=1.0)
    parser.add_argument("--lambda-fk-suppress", type=float, default=0.15)
    parser.add_argument("--lambda-fk-preserve", type=float, default=0.10)
    parser.add_argument("--lambda-phase", type=float, default=0.05)
    parser.add_argument("--lambda-structure", type=float, default=0.05)
    parser.add_argument("--lambda-residual-guard", type=float, default=0.05)
    return parser


def make_loader(args: argparse.Namespace, split: str) -> DataLoader:
    # train/val 使用同一个 Dataset 类，但内部按横向道位置做空间划分，防止 patch 泄漏。
    dataset = SeismicPatchDataset(
        data_root=args.data_root,
        split=split,
        patch_t=args.patch_t,
        patch_x=args.patch_x,
        stride_t=args.stride_t,
        stride_x=args.stride_x,
        val_fraction=args.val_fraction,
        mask_ratio=args.mask_ratio,
        seed=args.seed,
    )
    generator = torch.Generator()
    # DataLoader shuffle 也固定 generator，保证同一 seed 下 batch 顺序可复现。
    generator.manual_seed(args.seed + (0 if split == "train" else 10_000))
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(split == "train"),
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        drop_last=(split == "train"),
    )


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}


def run_epoch(
    model: SurfaceWaveRemovalNet,
    loader: DataLoader,
    criterion: SelfSupervisedSurfaceWaveLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    amp_enabled: bool,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    sums: Dict[str, float] = {}
    n_batches = 0
    for batch_raw in loader:
        batch = to_device(batch_raw, device)
        with torch.set_grad_enabled(training):
            with autocast_context(device, amp_enabled):
                # AMP 只包模型前向，节省显存；频域和相位 loss 后面强制 float32，避免半精度 FFT 不稳定。
                outputs = model(batch["model_input"])
            # FFT 和 Hilbert 相位损失保持 float32，减少 NaN 和相位数值误差。
            outputs = {key: value.float() for key, value in outputs.items()}
            loss, logs = criterion(outputs, batch["observed"].float(), batch["mask"].float())
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                # 梯度裁剪是数值安全措施，尤其是 SSM 扫描和 FFT loss 同时存在时更稳。
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                scaler.step(optimizer)
                scaler.update()
        for key, value in logs.items():
            sums[key] = sums.get(key, 0.0) + float(value.cpu())
        n_batches += 1
    return {key: value / max(n_batches, 1) for key, value in sums.items()}


def main() -> None:
    args = build_argparser().parse_args()
    # 固定 Python/NumPy/PyTorch/CUDA 相关随机性，满足可重复性要求。
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(args, "train")
    val_loader = make_loader(args, "val")
    # loss 配置单独保存，方便后续比较不同 f-k 或相位权重实验。
    loss_cfg = SelfSupervisedLossConfig(
        dt=args.dt,
        dx=args.dx,
        fmin=args.fmin,
        fmax=args.fmax,
        vmax=args.vmax,
        lambda_mask=args.lambda_mask,
        lambda_fk_suppress=args.lambda_fk_suppress,
        lambda_fk_preserve=args.lambda_fk_preserve,
        lambda_phase=args.lambda_phase,
        lambda_structure=args.lambda_structure,
        lambda_residual_guard=args.lambda_residual_guard,
    )
    # build_model 根据 model_variant 构造 full/no_haar/no_ssm/plain_resunet，用于严格消融。
    model = build_model(args.model_variant, in_ch=2, base_ch=args.base_ch, use_checkpoint=args.use_checkpoint).to(device)
    criterion = SelfSupervisedSurfaceWaveLoss(loss_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = make_grad_scaler(enabled=args.amp and device.type == "cuda")

    config = vars(args).copy()
    config["loss"] = asdict(loss_cfg)
    config["num_parameters"] = count_parameters(model)
    save_json(run_dir / "config.json", config)

    history = []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        # 每个 epoch 都做 validation；不等全部训练完再挑结果，避免选择性汇报。
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler, args.amp)
        val_metrics = run_epoch(model, val_loader, criterion, device, None, scaler, args.amp)
        scheduler.step()

        row = {"epoch": epoch, "lr": scheduler.get_last_lr()[0]}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)
        # metrics.jsonl 便于程序读取；loss_curve.json 便于直接画曲线。
        append_jsonl(run_dir / "metrics.jsonl", row)
        save_curve_json(run_dir / "loss_curve.json", history)

        val_loss = val_metrics["loss"]
        # last.pt 保存完整恢复状态；best.pt 保存验证集最优模型，后续预测默认用 best.pt。
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, epoch, best_val, config)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(run_dir / "best.pt", model, optimizer, scheduler, epoch, best_val, config)
        print(f"epoch={epoch:03d} train_loss={train_metrics['loss']:.6f} val_loss={val_loss:.6f}")


if __name__ == "__main__":
    main()
