"""
P3.5 — Early Fusion Failure Mechanism Analysis.

Analyzes WHY FK/Dip channel concatenation degrades performance.
Loads existing Phase 3 checkpoints (no new training) and compares
three dimensions between Amplitude-only and FK/Dip models:

  1. Feature Distribution — did FK channels distort amplitude features?
  2. Frequency Response — did FK/Dip cause over-response in certain bands?
  3. Attention Entropy — did extra channels dilute attention specificity?

Usage:
    python -m src.experiments.p35_mechanism_analysis
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def load_checkpoint(config_name: str):
    """Load a Phase 3 checkpoint."""
    ckpt_path = PROJECT_ROOT / "experiments" / "a_validation" / config_name / "checkpoint_best.pt"
    if not ckpt_path.exists():
        return None
    return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def analyze_feature_distribution(model_amp, model_fkdip, test_patches, output_dir):
    """Compare feature statistics in encoder level 1 between models."""
    print("\n[1/3] Feature Distribution Analysis")

    # Extract features from encoder_level1
    def get_enc1_features(model, x):
        with torch.no_grad():
            x = model.input_proj(x)
            # Pass through each block and collect intermediate features
            features = []
            for block in model.encoder_level1:
                x = block(x)
                features.append(x.clone())
            return features[-1]  # last block output

    from src.data.transforms import ComputeFK, ComputeDip
    from src.data.seismic_sample import SeismicSample

    amp_feats = []
    fkdip_feats = []

    for p in test_patches[:20]:
        x = torch.from_numpy(p).float().unsqueeze(0).unsqueeze(0)

        # Amplitude model (1ch input)
        x1 = x[:, :1, :, :]
        f1 = get_enc1_features(model_amp, x1)
        amp_feats.append(f1.flatten().numpy())

        # FK+Dip model (3ch — compute REAL FK and Dip, same as training)
        sample = SeismicSample(amplitude=p)
        sample = ComputeFK()(sample)
        sample = ComputeDip()(sample)
        fk = sample.attributes["fk"]  # (H, W) in dB
        dip = sample.attributes["dip"]  # (H, W) in ms/m

        # Match amplitude normalization from training (fix_dip_norm.py logic)
        amp_std = float(np.std(p))
        if amp_std < 1e-10:
            amp_std = 1.0
        fk_norm = (fk - np.mean(fk)) / (np.std(fk) + 1e-10) * amp_std
        d_mean, d_std = np.mean(dip), np.std(dip)
        dip_clipped = np.clip(dip, d_mean - 10 * d_std, d_mean + 10 * d_std)
        dip_norm = (dip_clipped - d_mean) / (d_std + 1e-10) * amp_std

        ch_fk = torch.from_numpy(fk_norm).float().unsqueeze(0).unsqueeze(0)
        ch_dip = torch.from_numpy(dip_norm).float().unsqueeze(0).unsqueeze(0)
        x3 = torch.cat([x[:, :1, :, :], ch_fk, ch_dip], dim=1)
        f3 = get_enc1_features(model_fkdip, x3)
        fkdip_feats.append(f3.flatten().numpy())

    amp_all = np.concatenate(amp_feats)
    fkdip_all = np.concatenate(fkdip_feats)

    # Stats comparison
    stats = {
        "amp_mean": float(np.mean(amp_all)),
        "amp_std": float(np.std(amp_all)),
        "fkdip_mean": float(np.mean(fkdip_all)),
        "fkdip_std": float(np.std(fkdip_all)),
        "mean_shift_ratio": float(abs(np.mean(amp_all) - np.mean(fkdip_all)) / (np.std(amp_all) + 1e-10)),
        "std_ratio": float(np.std(fkdip_all) / (np.std(amp_all) + 1e-10)),
    }

    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(amp_all, bins=100, alpha=0.5, density=True, label="Amplitude only", color="#1f77b4")
    ax.hist(fkdip_all, bins=100, alpha=0.5, density=True, label="FK+Dip (Early Fusion)", color="#d62728")
    ax.set_xlabel("Feature value", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(f"Feature Distribution Shift\nMean shift ratio = {stats['mean_shift_ratio']:.3f}, "
                 f"Std ratio = {stats['std_ratio']:.3f}", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(output_dir / "feature_distribution.pdf", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  Mean shift ratio: {stats['mean_shift_ratio']:.3f} (0 = same, >0.5 = large shift)")
    print(f"  Std ratio: {stats['std_ratio']:.3f} (1 = same)")
    return stats


def analyze_frequency_response(model_amp, model_fkdip, test_patches, output_dir):
    """Compare frequency response of encoder features."""
    print("\n[2/3] Frequency Response Analysis")

    def get_enc1_response(model, x):
        with torch.no_grad():
            x = model.input_proj(x)
            for block in model.encoder_level1:
                x = block(x)
            # Average over channels and spatial, then FFT over time axis
            x_avg = x.mean(dim=(1, 3))  # (B, H) — avg over channels and traces
            spec = torch.abs(torch.fft.rfft(x_avg, dim=1))
            return spec.mean(dim=0).numpy()  # average over batch

    amp_specs = []
    fkdip_specs = []

    from src.data.transforms import ComputeFK, ComputeDip
    from src.data.seismic_sample import SeismicSample

    for p in test_patches[:20]:
        x = torch.from_numpy(p).float().unsqueeze(0).unsqueeze(0)
        s1 = get_enc1_response(model_amp, x[:, :1, :, :])
        amp_specs.append(s1)

        # Compute real FK+Dip (same normalization as training)
        sample = SeismicSample(amplitude=p)
        sample = ComputeFK()(sample)
        sample = ComputeDip()(sample)
        fk = sample.attributes["fk"]
        dip = sample.attributes["dip"]
        amp_std = float(np.std(p)) or 1.0
        fk_norm = (fk - np.mean(fk)) / (np.std(fk) + 1e-10) * amp_std
        d_mean, d_std = np.mean(dip), np.std(dip)
        dip_clipped = np.clip(dip, d_mean - 10 * d_std, d_mean + 10 * d_std)
        dip_norm = (dip_clipped - d_mean) / (d_std + 1e-10) * amp_std

        ch_fk = torch.from_numpy(fk_norm).float().unsqueeze(0).unsqueeze(0)
        ch_dip = torch.from_numpy(dip_norm).float().unsqueeze(0).unsqueeze(0)
        x3 = torch.cat([x[:, :1, :, :], ch_fk, ch_dip], dim=1)
        s3 = get_enc1_response(model_fkdip, x3)
        fkdip_specs.append(s3)

    amp_spec = np.mean(amp_specs, axis=0)
    fkdip_spec = np.mean(fkdip_specs, axis=0)

    # Spectral similarity
    corr = np.corrcoef(amp_spec, fkdip_spec)[0, 1]
    ratio = fkdip_spec / (amp_spec + 1e-10)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(amp_spec, label="Amplitude only", color="#1f77b4")
    ax1.plot(fkdip_spec, label="FK+Dip (Early Fusion)", color="#d62728")
    ax1.set_xlabel("Frequency bin", fontsize=11)
    ax1.set_ylabel("Magnitude", fontsize=11)
    ax1.set_title(f"Frequency Response (corr={corr:.3f})", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.2)

    ax2.plot(ratio, color="#333333")
    ax2.axhline(y=1.0, color="gray", linestyle="--")
    ax2.set_xlabel("Frequency bin", fontsize=11)
    ax2.set_ylabel("FK+Dip / Amplitude ratio", fontsize=11)
    ax2.set_title("Frequency Response Ratio (>1 = boosted by FK+Dip)", fontsize=10)
    ax2.grid(alpha=0.2)

    fig.savefig(output_dir / "frequency_response.pdf", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  Spectral correlation: {corr:.3f} (1 = identical)")
    print(f"  Max ratio: {ratio.max():.2f}x at bin {ratio.argmax()}")
    return {"spectral_correlation": float(corr), "max_ratio": float(ratio.max())}


def analyze_attention_entropy(model_amp, model_fkdip, test_patches, output_dir):
    """
    Compare attention entropy.

    Lower entropy = more focused attention (good).
    If FK+Dip has higher entropy, it means the extra channels diluted
    the attention mechanism — the network attends more uniformly,
    which is less effective for selective denoising.
    """
    print("\n[3/3] Attention Entropy Analysis")

    # For Restormer's channel-wise MDTA, extract attention pattern
    # from the last transformer block of encoder_level1
    def get_attention_entropy(model, x):
        with torch.no_grad():
            x = model.input_proj(x)
            for block in model.encoder_level1:
                x_in = block.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                # MDTA attention is channel-wise (C, C)
                # Compute proxy: channel activation variance as inverse entropy
                # Lower variance across channels = more distributed = higher entropy
                ch_std = x_in.std(dim=(0, 2, 3))  # (C,) std per channel
                # Normalized entropy proxy: 1 - (max/std ratio)
                ch_max = ch_std.max()
                ch_mean = ch_std.mean()
                return float(1.0 - (ch_mean / (ch_max + 1e-10)))

    amp_ents = []
    fkdip_ents = []

    from src.data.transforms import ComputeFK, ComputeDip
    from src.data.seismic_sample import SeismicSample

    for p in test_patches[:20]:
        x = torch.from_numpy(p).float().unsqueeze(0).unsqueeze(0)
        e1 = get_attention_entropy(model_amp, x[:, :1, :, :])
        amp_ents.append(e1)

        # Compute real FK+Dip (same normalization as training)
        sample = SeismicSample(amplitude=p)
        sample = ComputeFK()(sample)
        sample = ComputeDip()(sample)
        fk = sample.attributes["fk"]
        dip = sample.attributes["dip"]
        amp_std = float(np.std(p)) or 1.0
        fk_norm = (fk - np.mean(fk)) / (np.std(fk) + 1e-10) * amp_std
        d_mean, d_std = np.mean(dip), np.std(dip)
        dip_clipped = np.clip(dip, d_mean - 10 * d_std, d_mean + 10 * d_std)
        dip_norm = (dip_clipped - d_mean) / (d_std + 1e-10) * amp_std

        ch_fk = torch.from_numpy(fk_norm).float().unsqueeze(0).unsqueeze(0)
        ch_dip = torch.from_numpy(dip_norm).float().unsqueeze(0).unsqueeze(0)
        x3 = torch.cat([x[:, :1, :, :], ch_fk, ch_dip], dim=1)
        e3 = get_attention_entropy(model_fkdip, x3)
        fkdip_ents.append(e3)

    amp_ent = np.mean(amp_ents)
    fkdip_ent = np.mean(fkdip_ents)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Amplitude only", "FK+Dip (Early Fusion)"], [amp_ent, fkdip_ent],
           color=["#1f77b4", "#d62728"], alpha=0.8)
    ax.set_ylabel("Channel Entropy Proxy", fontsize=11)
    ax.set_title(f"Attention Concentration\nLower = more focused (Amplitude: {amp_ent:.3f}, FK+Dip: {fkdip_ent:.3f})",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output_dir / "attention_entropy.pdf", dpi=150, bbox_inches="tight")
    plt.close(fig)

    delta = fkdip_ent - amp_ent
    print(f"  Amplitude entropy:  {amp_ent:.4f}")
    print(f"  FK+Dip entropy:     {fkdip_ent:.4f}")
    print(f"  Delta: {delta:+.4f} ({'diluted — attention less focused' if delta > 0 else 'unexpected — more focused'})")
    return {"amp_entropy": amp_ent, "fkdip_entropy": fkdip_ent, "delta": delta}


def run():
    output_dir = PROJECT_ROOT / "experiments" / "p35_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("P3.5 — Early Fusion Failure Mechanism Analysis")
    print("=" * 60)

    # Load checkpoints (using Gaussian + Amplitude and Gaussian + FK+Dip)
    ckpt_amp = load_checkpoint("gaussian_amplitude_rep0")
    ckpt_fkdip = load_checkpoint("gaussian_amplitude_fkdip_rep0")

    if ckpt_amp is None or ckpt_fkdip is None:
        print("ERROR: Phase 3 checkpoints not found.")
        print("  Expected: experiments/a_validation/gaussian_amplitude_rep0/checkpoint_best.pt")
        print("           experiments/a_validation/gaussian_amplitude_fkdip_rep0/checkpoint_best.pt")
        return

    from src.models.restormer import create_restormer

    model_amp = create_restormer(in_channels=1, dim=48)
    model_amp.load_state_dict(ckpt_amp["model_state_dict"])

    model_fkdip = create_restormer(in_channels=3, dim=48)
    model_fkdip.load_state_dict(ckpt_fkdip["model_state_dict"])

    # Load test patches
    patches_dir = PROJECT_ROOT / "data" / "patches" / "marmousi_gaussian" / "test"
    test_patches = [np.load(f)["amplitude"] for f in sorted(patches_dir.glob("*.npz"))[:30]]
    print(f"Loaded {len(test_patches)} test patches")

    results = {}
    results["feature_dist"] = analyze_feature_distribution(model_amp, model_fkdip, test_patches, output_dir)
    results["freq_response"] = analyze_frequency_response(model_amp, model_fkdip, test_patches, output_dir)
    results["attention"] = analyze_attention_entropy(model_amp, model_fkdip, test_patches, output_dir)

    # Summary
    print("\n" + "=" * 60)
    print("P3.5 SUMMARY")
    print("=" * 60)
    print(f"  Feature shift: {results['feature_dist']['mean_shift_ratio']:.3f} "
          f"({'significant distortion' if results['feature_dist']['mean_shift_ratio'] > 0.3 else 'small shift'})")
    print(f"  Frequency corr: {results['freq_response']['spectral_correlation']:.3f} "
          f"({'preserved' if results['freq_response']['spectral_correlation'] > 0.9 else 'altered'})")
    print(f"  Attention focus: {results['attention']['delta']:+.4f} "
          f"({'diluted' if results['attention']['delta'] > 0 else 'focused'})")

    import json
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    run()
