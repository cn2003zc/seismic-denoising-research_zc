"""=== Core ===
Few-shot Reptile meta-learning entrypoint.

中文说明：
这是可选的小样本适配实验，不是主实验第一阶段必须项。
它验证的假设是：如果每条测线/每个文件都看作一个任务，模型是否能通过少量 support patch
更快适应某个新工区的面波统计特征。
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import torch

from .baseline_models import build_model
from .data import MetaTaskSampler, SeismicPatchDataset, collate_meta_batch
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
    parser = argparse.ArgumentParser(description="Reptile few-shot meta-training for self-supervised attenuation.")
    # meta-steps 是外循环步数，inner-steps 是每个任务内部用 support set 适配的步数。
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--meta-steps", type=int, default=200)
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument("--k-support", type=int, default=2)
    parser.add_argument("--k-query", type=int, default=2)
    parser.add_argument("--meta-lr", type=float, default=1e-4)
    parser.add_argument("--inner-lr", type=float, default=5e-4)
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
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--dx", type=float, default=10.0)
    parser.add_argument("--fmin", type=float, default=2.0)
    parser.add_argument("--fmax", type=float, default=18.0)
    parser.add_argument("--vmax", type=float, default=900.0)
    parser.add_argument("--lambda-mask", type=float, default=1.0)
    parser.add_argument("--lambda-fk-suppress", type=float, default=0.15)
    parser.add_argument("--lambda-fk-preserve", type=float, default=0.10)
    parser.add_argument("--lambda-phase", type=float, default=0.05)
    parser.add_argument("--lambda-structure", type=float, default=0.05)
    parser.add_argument("--lambda-residual-guard", type=float, default=0.05)
    return parser


def batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def loss_on_batch(
    model: SurfaceWaveRemovalNet,
    criterion: SelfSupervisedSurfaceWaveLoss,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    amp_enabled: bool,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    batch = batch_to_device(batch, device)
    with autocast_context(device, amp_enabled):
        outputs = model(batch["model_input"])
    # FFT 和 Hilbert 相位损失保持 float32，和普通自监督训练保持一致。
    outputs = {key: value.float() for key, value in outputs.items()}
    return criterion(outputs, batch["observed"].float(), batch["mask"].float())


def main() -> None:
    args = build_argparser().parse_args()
    # 元学习采样、模型初始化、CUDA 随机性都由同一个 seed 控制。
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = SeismicPatchDataset(
        data_root=args.data_root,
        split="train",
        patch_t=args.patch_t,
        patch_x=args.patch_x,
        stride_t=args.stride_t,
        stride_x=args.stride_x,
        val_fraction=args.val_fraction,
        mask_ratio=args.mask_ratio,
        seed=args.seed,
    )
    val_dataset = SeismicPatchDataset(
        data_root=args.data_root,
        split="val",
        patch_t=args.patch_t,
        patch_x=args.patch_x,
        stride_t=args.stride_t,
        stride_x=args.stride_x,
        val_fraction=args.val_fraction,
        mask_ratio=args.mask_ratio,
        seed=args.seed + 1000,
    )
    # train_tasks/val_tasks 都按文件分组；一个文件内的 patch 构成一个少样本任务。
    train_tasks = MetaTaskSampler(train_dataset, seed=args.seed)
    val_tasks = MetaTaskSampler(val_dataset, seed=args.seed + 2000)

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
    criterion = SelfSupervisedSurfaceWaveLoss(loss_cfg)
    # 仍然使用同一套模型变体，保证“是否使用元学习”是单独变量。
    model = build_model(args.model_variant, in_ch=2, base_ch=args.base_ch).to(device)
    meta_optimizer = torch.optim.AdamW(model.parameters(), lr=args.meta_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(meta_optimizer, T_max=args.meta_steps)
    scaler = make_grad_scaler(enabled=args.amp and device.type == "cuda")

    config = vars(args).copy()
    config["loss"] = asdict(loss_cfg)
    config["num_parameters"] = count_parameters(model)
    config["meta_algorithm"] = "Reptile first-order update"
    save_json(run_dir / "config.json", config)

    history = []
    best_val = float("inf")
    for step in range(1, args.meta_steps + 1):
        support, query = train_tasks.sample(step, args.k_support, args.k_query)
        support_batch = collate_meta_batch(support)
        query_batch = collate_meta_batch(query)

        # Reptile 先复制一个 fast_model，在 support set 上做少量内循环更新。
        fast_model = copy.deepcopy(model).to(device)
        fast_optimizer = torch.optim.SGD(fast_model.parameters(), lr=args.inner_lr)
        fast_model.train()
        for _ in range(args.inner_steps):
            inner_loss, _ = loss_on_batch(fast_model, criterion, support_batch, device, args.amp)
            fast_optimizer.zero_grad(set_to_none=True)
            scaler.scale(inner_loss).backward()
            scaler.unscale_(fast_optimizer)
            torch.nn.utils.clip_grad_norm_(fast_model.parameters(), max_norm=0.5)
            scaler.step(fast_optimizer)
            scaler.update()

        query_loss, query_logs = loss_on_batch(fast_model, criterion, query_batch, device, args.amp)

        # Reptile：用原模型参数和 fast_model 参数的差值近似一阶 meta-gradient。
        # 这样不需要二阶梯度，代码和显存成本都更低，适合作为小样本探索基线。
        meta_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, fast_p in zip(model.parameters(), fast_model.parameters()):
                p.grad = (p.data - fast_p.data).detach().clone()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        meta_optimizer.step()
        scheduler.step()

        if step % max(1, args.meta_steps // 20) == 0 or step == 1:
            # 验证时模拟“新任务先用 support 适配，再在 query 上评估”的小样本流程。
            val_support, val_query = val_tasks.sample(step, args.k_support, args.k_query)
            val_model = copy.deepcopy(model).to(device)
            val_optimizer = torch.optim.SGD(val_model.parameters(), lr=args.inner_lr)
            val_support_batch = collate_meta_batch(val_support)
            val_query_batch = collate_meta_batch(val_query)
            val_loss_inner, _ = loss_on_batch(val_model, criterion, val_support_batch, device, args.amp)
            val_optimizer.zero_grad(set_to_none=True)
            val_loss_inner.backward()
            torch.nn.utils.clip_grad_norm_(val_model.parameters(), max_norm=0.5)
            val_optimizer.step()
            val_loss, val_logs = loss_on_batch(val_model, criterion, val_query_batch, device, args.amp)
            val_loss_value = float(val_loss.detach().cpu())
        else:
            val_logs = {}
            val_loss_value = best_val

        row = {"step": step, "lr": scheduler.get_last_lr()[0], "query_loss": float(query_loss.detach().cpu())}
        row.update({f"query_{k}": float(v.cpu()) for k, v in query_logs.items()})
        row.update({f"val_{k}": float(v.cpu()) for k, v in val_logs.items()})
        history.append(row)
        # 元学习日志同样保存为 jsonl/json，便于和普通 selfsup 训练曲线放在一起比较。
        append_jsonl(run_dir / "metrics.jsonl", row)
        save_curve_json(run_dir / "loss_curve.json", history)
        save_checkpoint(run_dir / "last.pt", model, meta_optimizer, scheduler, step, best_val, config)
        if val_loss_value < best_val:
            best_val = val_loss_value
            save_checkpoint(run_dir / "best.pt", model, meta_optimizer, scheduler, step, best_val, config)
        print(f"step={step:04d} query_loss={row['query_loss']:.6f} best_val={best_val:.6f}")


if __name__ == "__main__":
    main()
