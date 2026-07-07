"""=== Core ===
Dataset code for self-supervised seismic patch training.

中文说明：
这个文件只负责把地震剖面/道集切成可训练 patch，并保证实验数据安全：
1. 不做全数据集归一化，避免把验证/测试统计泄漏到训练；
2. train/val/test 按横向道位置划分，降低相邻 patch 重叠造成的泄漏；
3. 自监督训练使用随机 mask，但每个样本的 mask 由 seed 固定，便于复现实验。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class PatchRecord:
    # 只记录 patch 的来源和左上角位置，不把大数组常驻内存，适合较大的 SEG-Y 转 npy 数据。
    file_index: int
    time_start: int
    trace_start: int


def _load_2d_npy(path: Path) -> np.ndarray:
    # 允许 [T,N] 或 [1,T,N]，因为不同预处理脚本可能会保留一个通道维。
    # 使用 mmap 读取 .npy，初始化 Dataset 时只需要 shape，取样时也只切当前 patch，适合 FORGE 这种多炮集数据。
    arr = np.load(path, mmap_mode="r")
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"{path} must have shape [T, N] or [1, T, N], got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def per_trace_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize each trace independently; no full-dataset statistics are used."""
    # 每一道 trace 独立归一化，符合地震处理中常见的道级振幅标准化思路。
    # 这样不会把某个工区/文件的整体统计提前暴露给模型。
    mean = x.mean(dim=-2, keepdim=True)
    std = x.std(dim=-2, keepdim=True).clamp_min(eps)
    return (x - mean) / std


class SeismicPatchDataset(Dataset):
    """Self-supervised seismic patch dataset.

    Files:
        Expects .npy files with shape [T, N] or [1, T, N].

    Output:
        model_input: float32 tensor [2, patch_t, patch_x]
            channel 0 is the masked gather; channel 1 is the binary mask.
        observed: float32 tensor [1, patch_t, patch_x]
            per-trace normalized original patch.
        mask: float32 tensor [1, patch_t, patch_x]
            1 where the input was hidden for masked consistency.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        patch_t: int = 128,
        patch_x: int = 64,
        stride_t: int = 64,
        stride_x: int = 32,
        val_fraction: float = 0.2,
        test_fraction: float = 0.0,
        mask_ratio: float = 0.08,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in [0, 1)")

        self.data_root = Path(data_root)
        self.split = split
        self.patch_t = patch_t
        self.patch_x = patch_x
        self.stride_t = stride_t
        self.stride_x = stride_x
        self.mask_ratio = mask_ratio
        self.seed = seed

        self.files = sorted(self.data_root.rglob("*.npy"))
        if not self.files:
            raise FileNotFoundError(f"No .npy files found under {self.data_root}")

        self.shapes: List[Tuple[int, int]] = []
        for path in self.files:
            # 初始化阶段只读取 shape，用于建立 patch 索引；真正的数据在 __getitem__ 中按需读取。
            arr = _load_2d_npy(path)
            self.shapes.append((arr.shape[0], arr.shape[1]))

        self.records = self._build_records(val_fraction, test_fraction)
        if not self.records:
            raise RuntimeError(f"No {split} patches found. Reduce patch size or stride.")

    def _split_for_trace_center(self, center: float, n_traces: int, val_fraction: float, test_fraction: float) -> str:
        # 按 patch 中心道号做空间划分，避免训练和验证 patch 来自同一横向接收道范围。
        # 这比随机 patch 划分更严格，尤其适合地震剖面这类强空间相关数据。
        train_end = n_traces * max(0.0, 1.0 - val_fraction - test_fraction)
        val_end = n_traces * max(0.0, 1.0 - test_fraction)
        if center < train_end:
            return "train"
        if center < val_end:
            return "val"
        return "test"

    @staticmethod
    def _file_group_key(path: Path) -> str:
        # FORGE 文件名形如 forge2d_0000_100_...，其中第三段通常是炮号。
        # 4s/16s 两批同炮号数据用同一个 group key，避免同一炮号落入 train 和 val 两边。
        parts = path.stem.split("_")
        if len(parts) >= 3 and parts[0] == "forge2d":
            return f"forge2d_shot_{parts[2]}"
        return path.stem

    def _split_for_file(self, file_index: int, val_fraction: float, test_fraction: float) -> str:
        # 当单炮道数太少，无法留出足够宽的横向 val/test 区域时，退回到文件/炮号级划分。
        # 使用 md5 而不是 Python 内置 hash，保证不同机器、不同进程上划分结果一致。
        key = self._file_group_key(self.files[file_index])
        score = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        train_end = max(0.0, 1.0 - val_fraction - test_fraction)
        val_end = max(0.0, 1.0 - test_fraction)
        if score < train_end:
            return "train"
        if score < val_end:
            return "val"
        return "test"

    def _build_records(self, val_fraction: float, test_fraction: float) -> List[PatchRecord]:
        records: List[PatchRecord] = []
        for file_index, (n_time, n_traces) in enumerate(self.shapes):
            if n_time < self.patch_t or n_traces < self.patch_x:
                continue
            use_file_split = (
                (val_fraction > 0.0 and n_traces * val_fraction < self.patch_x)
                or (test_fraction > 0.0 and n_traces * test_fraction < self.patch_x)
            )
            file_split = self._split_for_file(file_index, val_fraction, test_fraction) if use_file_split else None
            # 滑窗切 patch：stride 越小样本越多，但相邻样本相关性越强；实验报告中需要固定该设置。
            for t0 in range(0, n_time - self.patch_t + 1, self.stride_t):
                for x0 in range(0, n_traces - self.patch_x + 1, self.stride_x):
                    center = x0 + 0.5 * self.patch_x
                    split = file_split or self._split_for_trace_center(center, n_traces, val_fraction, test_fraction)
                    if split == self.split:
                        records.append(PatchRecord(file_index, t0, x0))
        return records

    def __len__(self) -> int:
        return len(self.records)

    def _make_mask(self, shape: Tuple[int, int], idx: int) -> torch.Tensor:
        generator = torch.Generator()
        # 每个 idx 的 mask 固定，保证同一 seed 下训练/验证 loss 可重复。
        generator.manual_seed(self.seed + idx)
        mask = torch.rand(shape, generator=generator) < self.mask_ratio
        return mask.float().unsqueeze(0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str | int]:
        rec = self.records[idx]
        arr = _load_2d_npy(self.files[rec.file_index])
        patch = arr[rec.time_start : rec.time_start + self.patch_t, rec.trace_start : rec.trace_start + self.patch_x]
        observed = torch.from_numpy(patch.copy()).unsqueeze(0)
        observed = per_trace_normalize(observed)

        mask = self._make_mask((self.patch_t, self.patch_x), idx)
        # mask=1 的位置被置零，模型需要根据上下文恢复；mask 通道同时输入模型，避免把置零误判为真实振幅。
        masked = observed * (1.0 - mask)
        model_input = torch.cat([masked, mask], dim=0)
        return {
            "model_input": model_input.float(),
            "observed": observed.float(),
            "mask": mask.float(),
            "file": str(self.files[rec.file_index]),
            "file_index": rec.file_index,
        }


class SupervisedNPZPatchDataset(Dataset):
    """=== Core ===
    Supervised patch dataset for synthetic experiments with clean references.

    Files:
        Expects .npz files with keys:
            noisy: [T, N]
            clean: [T, N]

    Output:
        model_input: float32 tensor [2, T, N]
            channel 0 is noisy; channel 1 is all-zero mask.
        target: float32 tensor [1, T, N]
            clean target normalized with noisy trace statistics.
        observed: float32 tensor [1, T, N]
            normalized noisy input for compatibility with evaluators.
    """

    def __init__(self, data_root: str | Path, split: str) -> None:
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self.root = Path(data_root) / split
        self.files = sorted(self.root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found under {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        path = self.files[idx]
        data = np.load(path)
        noisy = torch.from_numpy(data["noisy"].astype(np.float32)).unsqueeze(0)
        clean = torch.from_numpy(data["clean"].astype(np.float32)).unsqueeze(0)

        # 监督合成数据中，clean 必须使用 noisy 的均值和标准差归一化。
        # 这样模型输入和目标处在同一尺度，同时不会使用 clean 的统计信息作弊。
        mean = noisy.mean(dim=-2, keepdim=True)
        std = noisy.std(dim=-2, keepdim=True).clamp_min(1e-8)
        noisy_n = (noisy - mean) / std
        clean_n = (clean - mean) / std
        mask = torch.zeros_like(noisy_n)
        return {
            "model_input": torch.cat([noisy_n, mask], dim=0).float(),
            "observed": noisy_n.float(),
            "target": clean_n.float(),
            "mask": mask.float(),
            "file": str(path),
        }


class MetaTaskSampler:
    """=== Support ===
    Groups dataset indices by file so each file can act as one few-shot task.
    """

    def __init__(self, dataset: SeismicPatchDataset, seed: int = 42) -> None:
        self.dataset = dataset
        self.seed = seed
        # 少样本任务以“文件/测线”为单位组织，使 support/query 来自同一局部工区，更接近小样本适配场景。
        groups: Dict[int, List[int]] = {}
        for idx, rec in enumerate(dataset.records):
            groups.setdefault(rec.file_index, []).append(idx)
        self.groups = {k: v for k, v in groups.items() if len(v) >= 2}
        if not self.groups:
            raise RuntimeError("Meta learning needs at least one file with two patches.")
        self.task_ids = sorted(self.groups.keys())

    def sample(self, step: int, k_support: int, k_query: int) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
        generator = torch.Generator()
        # step 控制采样随机性，保证 meta-learning 每一步可重放。
        generator.manual_seed(self.seed + step)
        task_id = self.task_ids[int(torch.randint(len(self.task_ids), (1,), generator=generator).item())]
        indices = self.groups[task_id]
        total = k_support + k_query
        chosen = torch.randint(len(indices), (total,), generator=generator).tolist()
        chosen_indices = [indices[i] for i in chosen]
        support = [self.dataset[i] for i in chosen_indices[:k_support]]
        query = [self.dataset[i] for i in chosen_indices[k_support:]]
        return support, query


def collate_meta_batch(samples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    # Meta-learning 的 support/query 是手工采样出来的 list，这里只把核心 tensor 堆成 batch。
    return {
        "model_input": torch.stack([s["model_input"] for s in samples], dim=0),
        "observed": torch.stack([s["observed"] for s in samples], dim=0),
        "mask": torch.stack([s["mask"] for s in samples], dim=0),
    }
