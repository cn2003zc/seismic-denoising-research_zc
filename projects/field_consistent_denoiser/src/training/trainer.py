"""
Training loop for seismic denoising experiments.

Supports the 3×4 factorial validation experiment (Phase 3):
  - 3 noise types × 4 input representations
  - Config-driven: each experiment is defined by a YAML/dict config
  - Logs all metrics, checkpoints, and generates comparison figures
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


# ===================================================================
# Simple numpy-patch dataset for training
# ===================================================================

class DenoisingDataset(Dataset):
    """PyTorch Dataset wrapping numpy patches for denoising.

    Supports multi-channel input: if `attributes` list is provided,
    the corresponding pre-computed attributes are stacked as channels.
    """

    def __init__(
        self,
        noisy_patches: np.ndarray,
        clean_patches: np.ndarray,
        attributes: Optional[dict[str, np.ndarray]] = None,
    ):
        self.noisy = noisy_patches
        self.clean = clean_patches
        self.attrs = attributes or {}

    def __len__(self):
        return len(self.noisy)

    def __getitem__(self, idx):
        # Build multi-channel input
        noisy = self.noisy[idx]
        channels = [noisy]
        target_shape = noisy.shape
        for key in sorted(self.attrs.keys()):
            attr = self.attrs[key][idx]
            if attr.shape != target_shape:
                import warnings
                warnings.warn(
                    f"Attribute '{key}' shape {attr.shape} != noisy shape {target_shape}. "
                    f"Skipping this attribute."
                )
                continue
            channels.append(attr)

        x = np.stack(channels, axis=0)  # (C, H, W)
        y = self.clean[idx][np.newaxis, :, :]  # (1, H, W)
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


# ===================================================================
# Trainer
# ===================================================================

class Trainer:
    """Training loop with logging, checkpointing, and early stopping."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        # Optimizer
        lr = config.get("lr", 1e-4)
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.get("epochs", 200)
        )

        # Loss
        self.criterion = nn.L1Loss()  # L1 + optionally MS-SSIM or gradient loss

        # AMP (Automatic Mixed Precision) for GPU memory savings
        self.use_amp = device.startswith("cuda") and config.get("use_amp", True)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Logging
        self.log_dir = Path(config.get("log_dir", "experiments/logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []

    def train(self, epochs: Optional[int] = None):
        epochs = epochs or self.config.get("epochs", 200)
        print(f"Training {self.config.get('name', 'model')} for {epochs} epochs")
        print(f"  Params: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  Device: {self.device}")

        t0 = time.time()
        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch()
            val_loss = self._validate()
            self.scheduler.step()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            # Checkpoint
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self._save_checkpoint("best")

            # Log
            if epoch % 20 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{epochs}  "
                      f"train_loss={train_loss:.4f}  "
                      f"val_loss={val_loss:.4f}  "
                      f"lr={self.scheduler.get_last_lr()[0]:.2e}")

        elapsed = time.time() - t0
        print(f"  Done in {elapsed/60:.1f}min — best val_loss={self.best_val_loss:.4f} @ epoch {self.best_epoch}")

        # Save final
        self._save_checkpoint("final")
        self._save_history()

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for x, y in self.train_loader:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                pred = self.model(x)
                loss = self.criterion(pred, y)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            pred = self.model(x)
            loss = self.criterion(pred, y)
            total_loss += loss.item()
        return total_loss / len(self.val_loader)

    def _save_checkpoint(self, tag: str):
        path = self.log_dir / f"checkpoint_{tag}.pt"
        torch.save({
            "epoch": self.best_epoch if tag == "best" else len(self.train_losses),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(self.device)
                if torch.cuda.is_available() else None,
            "numpy_rng_state": np.random.get_state(),
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "config": self.config,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }, path)

    def _save_history(self):
        with open(self.log_dir / "history.json", "w") as f:
            json.dump({
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
                "best_val_loss": self.best_val_loss,
                "best_epoch": self.best_epoch,
                "config": self.config,
            }, f, indent=2)

    def load_best(self):
        path = self.log_dir / "checkpoint_best.pt"
        if path.exists():
            ckpt = torch.load(path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            best_val = ckpt.get("best_val_loss", "N/A")
            print(f"Loaded best checkpoint (epoch {ckpt['epoch']}, val_loss={best_val})")

    def resume(self, tag: str = "final"):
        """Fully resume training from a checkpoint (model, optimizer, scheduler, RNG)."""
        path = self.log_dir / f"checkpoint_{tag}.pt"
        if not path.exists():
            raise FileNotFoundError(f"No checkpoint at {path}")
        ckpt = torch.load(path, map_location=self.device)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        torch.set_rng_state(ckpt["torch_rng_state"])
        if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"])
        np.random.set_state(ckpt["numpy_rng_state"])
        self.best_val_loss = ckpt["best_val_loss"]
        self.best_epoch = ckpt["best_epoch"]
        self.train_losses = ckpt["train_losses"]
        self.val_losses = ckpt["val_losses"]

        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {ckpt['epoch']}, best_val_loss={self.best_val_loss:.4f}")
        return start_epoch


# ===================================================================
# Quick training utility
# ===================================================================

def quick_train(
    model: nn.Module,
    train_noisy: np.ndarray,
    train_clean: np.ndarray,
    val_noisy: np.ndarray,
    val_clean: np.ndarray,
    config: dict,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Trainer:
    """Train a model with numpy arrays directly (no boilerplate)."""
    train_ds = DenoisingDataset(train_noisy, train_clean)
    val_ds = DenoisingDataset(val_noisy, val_clean)

    train_loader = DataLoader(train_ds, batch_size=config.get("batch_size", 8),
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.get("batch_size", 8),
                            shuffle=False, num_workers=0, pin_memory=True)

    trainer = Trainer(model, train_loader, val_loader, config, device=device)
    trainer.train()
    trainer.load_best()
    return trainer
