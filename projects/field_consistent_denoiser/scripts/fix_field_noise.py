"""Normalize field patches to match synthetic noise level."""
import numpy as np
from pathlib import Path

pd = Path('data/patches/marmousi_field_extracted')
clean_pd = Path('data/patches/marmousi_clean')

for split in ['train','val','test']:
    for f in sorted((pd/split).glob('*.npz')):
        d = np.load(f, allow_pickle=True)
        clean_f = clean_pd/split/f.name
        if not clean_f.exists():
            continue
        clean = np.load(clean_f)['amplitude']
        noise = d['noise']
        noise = noise / (noise.std() + 1e-10) * 0.1
        # Rebuild patch with scaled noise
        meta = d['meta'].item() if 'meta' in d else {}
        np.savez_compressed(f, amplitude=(clean+noise).astype(np.float32),
                           noise=noise.astype(np.float32), clean=clean.astype(np.float32),
                           meta=meta)
    print(f'{split}: done')
print('Field patches normalized')
