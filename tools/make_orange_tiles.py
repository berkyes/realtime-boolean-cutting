"""Make generated orange surfaces periodic using offset/overlap crossfades.

Opposite edges are adjacent samples, never duplicated rows or columns.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('C:/Users/berk/.codex/generated_images/01a207f5-39aa-7be0-9cb1-845bb9e6b696')
SOURCES = {
    'orange_skin': 'exec-7e1abe69-f19f-4bfb-ae22-1dc9565b0f99.png',
    'orange_flesh': 'exec-fd532f82-191a-4078-b8f8-826ab121f3d0.png',
}

def crossfade(a, axis, size=1024):
    a = np.moveaxis(a, axis, 0)
    overlap = len(a) - size
    assert overlap >= 32
    out = a[:size].copy()
    t = np.linspace(0, 1, overlap, dtype=np.float32)
    # Quintic fade has zero first and second derivatives at both ends.
    w = (t**3 * (t * (6*t - 15) + 10))[:, None, None]
    out[:overlap] = a[size:] * (1-w) + a[:overlap] * w
    # The wrap now steps from original sample size-1 to size, not size-1 to 0.
    assert np.array_equal(out[-1], a[size-1])
    assert np.array_equal(out[0], a[size])
    return np.moveaxis(out, 0, axis)

def edge_stats(a):
    a = a.astype(np.float32)
    result = {}
    for axis, name in ((1, 'left_right'), (0, 'top_bottom')):
        b = np.moveaxis(a, axis, 0)
        wrap = np.abs(b[0] - b[-1])
        inside = np.abs(np.diff(b, axis=0))
        near = np.concatenate((np.abs(b[1]-b[0]).ravel(), np.abs(b[-1]-b[-2]).ravel()))
        result[name] = {
            'wrap_mean_rgb_step': round(float(wrap.mean()), 4),
            'interior_mean_rgb_step': round(float(inside.mean()), 4),
            'adjacent_mean_rgb_step': round(float(near.mean()), 4),
            'duplicate_edge': bool(np.array_equal(b[0], b[-1])),
        }
    return result

def main():
    destination = ROOT / 'textures/fruits'
    qa = ROOT / 'tmp/orange_texture_qa'
    destination.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, filename in SOURCES.items():
        a = np.asarray(Image.open(SOURCE / filename).convert('RGB'), dtype=np.float32)
        before = edge_stats(a)
        for axis in (1, 0):
            a = crossfade(a, axis)
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
        after = edge_stats(a)
        for stats in after.values():
            assert not stats['duplicate_edge']
            assert stats['wrap_mean_rgb_step'] < stats['adjacent_mean_rgb_step'] * 1.5
        target = destination / (name + '.png')
        Image.fromarray(a).save(target)
        with Image.open(target) as saved:
            assert saved.size == (1024, 1024) and saved.format == 'PNG'
            assert np.array_equal(np.asarray(saved), a)
        # Review copies are outside the requested final folder.
        Image.fromarray(np.tile(a, (2, 2, 1))).resize((1536, 1536), Image.Resampling.LANCZOS).save(qa / (name + '_2x2.png'))
        report[name] = {'path': str(target), 'size': [1024, 1024], 'before': before, 'after': after}
    (qa / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
