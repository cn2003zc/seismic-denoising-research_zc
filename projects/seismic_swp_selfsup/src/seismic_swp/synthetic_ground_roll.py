"""=== Support ===
Synthetic ground-roll generator for controlled Marmousi experiments.

中文说明：
这个文件只用于构造“可控合成面波”监督实验，不代表真实野外面波的完整物理过程。
它的价值是提供 clean/noisy 对，用来检查模型结构和 loss 是否具备基本去面波能力。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class GroundRollConfig:
    # dt/dx 应和 clean section 的采样设置一致；如果不一致，生成的视速度范围会失真。
    dt: float = 0.004
    dx: float = 10.0
    min_velocity: float = 300.0
    max_velocity: float = 900.0
    # 面波通常偏低频，这里默认 4-14 Hz，只作为合成实验的可控假设。
    min_freq: float = 4.0
    max_freq: float = 14.0
    n_events: int = 3
    amplitude: float = 0.8
    decay: float = 0.8
    random_noise_std: float = 0.03


def robust_scale(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Scale a section by robust per-section amplitude."""
    # 用 99 分位振幅缩放，比用最大值更不容易被异常尖峰控制尺度。
    scale = np.percentile(np.abs(x), 99.0)
    return (x / max(float(scale), eps)).astype(np.float32)


def generate_ground_roll(shape: Tuple[int, int], cfg: GroundRollConfig, seed: int) -> np.ndarray:
    """Generate low-frequency, low-apparent-velocity coherent noise.

    Output shape is [T, N]. The model is deliberately simple: a small number of
    dispersive-looking sinusoidal packets with offset-dependent arrival time.
    """
    rng = np.random.default_rng(seed)
    n_time, n_trace = shape
    # t 是时间采样轴，x 是接收道横向偏移轴；二者共同决定面波到时。
    t = np.arange(n_time, dtype=np.float32) * cfg.dt
    x = np.arange(n_trace, dtype=np.float32) * cfg.dx
    noise = np.zeros(shape, dtype=np.float32)

    for _ in range(cfg.n_events):
        # 每个 event 是一个低频、低视速度、横向连续的波包，用来近似 ground roll 主要表现。
        velocity = rng.uniform(cfg.min_velocity, cfg.max_velocity)
        freq = rng.uniform(cfg.min_freq, cfg.max_freq)
        phase = rng.uniform(-np.pi, np.pi)
        start = rng.uniform(0.02, 0.18)
        width = rng.uniform(0.08, 0.18)
        amp = cfg.amplitude * rng.uniform(0.6, 1.2)
        dispersion = rng.uniform(-0.25, 0.25)
        for ix, offset in enumerate(x):
            # arrival 随 offset/velocity 增加，形成倾斜强相干事件。
            arrival = start + offset / velocity
            # local_freq 加入轻微变化，模拟面波频散感，但不声称是真实频散方程。
            local_freq = freq * (1.0 + dispersion * np.tanh((t - arrival) / max(width, 1e-6)))
            envelope = np.exp(-((t - arrival) ** 2) / (2.0 * width**2))
            # attenuation 让晚时能量衰减，避免合成噪声在整段时间内过强。
            attenuation = np.exp(-cfg.decay * t)
            noise[:, ix] += amp * envelope * attenuation * np.sin(2.0 * np.pi * local_freq * (t - arrival) + phase)

    if cfg.random_noise_std > 0:
        # 少量随机噪声用于提高合成数据多样性，但主噪声仍是相干面波。
        noise += rng.normal(0.0, cfg.random_noise_std, size=shape).astype(np.float32)
    return noise.astype(np.float32)


def add_ground_roll(clean: np.ndarray, cfg: GroundRollConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return noisy section and injected noise, both float32 [T, N]."""
    # 先稳健归一化 clean，再注入面波；这样不同 clean section 的噪声强度可比。
    clean_scaled = robust_scale(clean.astype(np.float32, copy=False))
    noise = generate_ground_roll(clean_scaled.shape, cfg, seed)
    noisy = clean_scaled + noise
    return noisy.astype(np.float32), noise.astype(np.float32)
