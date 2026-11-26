"""Prepare the measured street geometry for the animated paper teaser."""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source_root', type=Path, help='Vista4Driving checkout containing paper/ and assets/vehicles/')
ROOT = parser.parse_args().source_root.resolve()
OUT = Path(__file__).resolve().parent
source = ROOT / 'paper/teaser_tjunction149_gold'
with np.load(source / 'scene.npz') as z:
    keep = (~z['frustum_inside']) & (z['frustum_random'] < .75 * np.exp(-z['frustum_distance'] / 8))
    ids = np.flatnonzero(keep)
    rng = np.random.default_rng(149)
    if len(ids) > 190000:
        ids = np.sort(rng.choice(ids, 190000, replace=False))
    xyz = z['points'][ids].astype('<f4')
    rgba = np.empty((len(ids), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(z['colors_vivid'][ids] * 255, 0, 255)
    rgba[:, 3] = np.clip(.9 * np.exp(-z['frustum_distance'][ids] / 10.8) * 255, 0, 255)
    (OUT / 'cloud.bin').write_bytes(np.array([len(ids)], dtype='<u4').tobytes() + xyz.tobytes() + rgba.tobytes())
    (OUT / 'scene.json').write_text(json.dumps({'outline': z['beam_outline'].tolist()}))
shutil.copy2(source / 'frustum_surface.glb', OUT / 'surface.glb')
shutil.copy2(ROOT / 'assets/vehicles/vinish_executive_sedan/sedan.glb', OUT / 'sedan.glb')
print(f'Prepared {len(ids):,} measured points and the RGB surface.')
