"""Fix Dip/FK normalization in run_validation.py on server."""
import sys; sys.path.insert(0, '.')
from pathlib import Path

# Read current file
fpath = Path('src/experiments/run_validation.py')
content = fpath.read_text()

# New compute_attribute function
new_func = '''def compute_attribute(patches: np.ndarray, attr_name: str) -> np.ndarray:
    """Compute FK or Dip attribute, normalized to match amplitude range."""
    from src.data.seismic_sample import SeismicSample
    result = []
    for p in patches:
        sample = SeismicSample(amplitude=p)
        amp_std = float(np.std(p))
        if amp_std < 1e-10:
            amp_std = 1.0
        if attr_name == "fk":
            sample = ComputeFK()(sample)
            fk = sample.attributes["fk"]
            fk = (fk - np.mean(fk)) / (np.std(fk) + 1e-10) * amp_std
            result.append(fk.astype(np.float32))
        elif attr_name == "dip":
            sample = ComputeDip()(sample)
            dip = sample.attributes["dip"]
            d_mean, d_std = np.mean(dip), np.std(dip)
            dip = np.clip(dip, d_mean - 10*d_std, d_mean + 10*d_std)
            dip = (dip - d_mean) / (d_std + 1e-10) * amp_std
            result.append(dip.astype(np.float32))
    return np.stack(result, axis=0)
'''

# Find and replace
old_start = content.find('def compute_attribute(')
old_end = content.find('\ndef run_experiments(', old_start)
new_content = content[:old_start] + new_func + '\n' + content[old_end:]
fpath.write_text(new_content)
print('Fixed run_validation.py')
