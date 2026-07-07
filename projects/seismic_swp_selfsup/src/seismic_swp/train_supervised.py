"""=== Core ===
Supervised training for synthetic Marmousi ground-roll experiments.

中文说明：
这个脚本不是主创新点，而是“合成可控上界实验”。
它用于回答：在 clean 标签已知、面波由程序注入时，当前模型结构是否具备去除面波并保护反射的能力。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader

from .baseline_models import build_model
from .data import SupervisedNPZPatchDataset
from .losses import SupervisedDenoisingLoss, SupervisedLossConfig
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
    parser = argparse.ArgumentParser(description="Supervised synthetic seismic denoising training.")
    # supervised 数据应由 prepare_marmousi_ground_roll.py 生成，目录下包含 train/val/test 三个 split。
    parser.add_argument("--data-root", type=str, required=True, help="Root containing train/val/test .npz splits.")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-ch", type=int, default=24)
    parser.add_argument("--model-variant", choices=["full", "no_haar", "no_ssm", "plain_resunet"], default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lambda-l1", type=float, default=1.0)
    parser.add_argument("--lambda-spectrum", type=float, default=0.05)
    parser.add_argument("--lambda-phase", type=float, default=0.05)
    parser.add_argument("--lambda-structure", type=float, default=0.05)
    return parser


def make_loader(args: argparse.Namespace, split: str) -> DataLoader:
    dataset = SupervisedNPZPatchDataset(args.data_root, split)
    generator = torch.Generator()
    # 固定 shuffle 顺序，保证同样 seed 和同样数据时曲线可复现。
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


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # PSNR 只作为合成实验的辅助指标；真实无标签数据不能用它评价。
    mse = torch.mean((pred - target) ** 2)
    peak = torch.clamp(torch.max(torch.abs(target)), min=eps)
    return 20.0 * torch.log10(peak / torch.sqrt(torch.clamp(mse, min=eps)))


def run_epoch(model, loader, criterion, device, optimizer, scaler, amp_enabled: bool) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    sums: Dict[str, float] = {}
    n_batches = 0
    for raw in loader:
        batch = to_device(raw, device)
        with torch.set_grad_enabled(training):
            with autocast_context(device, amp_enabled):
                # AMP 用于降低 3080Ti 显存压力；loss 计算前转回 float32。
                outputs = model(batch["model_input"])
            outputs = {key: value.float() for key, value in outputs.items()}
            loss, logs = criterion(outputs, batch["target"].float(), batch["observed"].float())
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                # 固定 max_norm=0.5，避免复杂模块训练早期梯度爆炸。
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                scaler.step(optimizer)
                scaler.update()
        mae = torch.mean(torch.abs(outputs["clean"].detach() - batch["target"]))
        batch_psnr = psnr(outputs["clean"].detach(), batch["target"])
        # mae/psnr 不参与反传，只写入日志用于合成数据对比。
        logs = {**logs, "mae": mae.detach(), "psnr": batch_psnr.detach()}
        for key, value in logs.items():
            sums[key] = sums.get(key, 0.0) + float(value.cpu())
        n_batches += 1
    return {key: value / max(n_batches, 1) for key, value in sums.items()}


def main() -> None:
    args = build_argparser().parse_args()
    # 训练入口第一步固定随机性，保证 checkpoint、日志、batch 顺序尽可能可复现。
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(args, "train")
    val_loader = make_loader(args, "val")
    loss_cfg = SupervisedLossConfig(
        lambda_l1=args.lambda_l1,
        lambda_spectrum=args.lambda_spectrum,
        lambda_phase=args.lambda_phase,
        lambda_structure=args.lambda_structure,
    )
    # model_variant 与自监督脚本保持一致，使 supervised ablation 可以对齐比较。
    model = build_model(args.model_variant, in_ch=2, base_ch=args.base_ch).to(device)
    criterion = SupervisedDenoisingLoss(loss_cfg)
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
        # 监督实验同样每轮验证，best.pt 只由验证集 loss 决定。
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler, args.amp)
        val_metrics = run_epoch(model, val_loader, criterion, device, None, scaler, args.amp)
        scheduler.step()
        row = {"epoch": epoch, "lr": scheduler.get_last_lr()[0]}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)
        # 所有日志保存成结构化文本，后续可以直接汇总成表格或画图。
        append_jsonl(run_dir / "metrics.jsonl", row)
        save_curve_json(run_dir / "loss_curve.json", history)
        val_loss = val_metrics["loss"]
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, epoch, best_val, config)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(run_dir / "best.pt", model, optimizer, scheduler, epoch, best_val, config)
        print(f"epoch={epoch:03d} train_loss={train_metrics['loss']:.6f} val_loss={val_loss:.6f} val_psnr={val_metrics['psnr']:.3f}")


if __name__ == "__main__":
    main()
