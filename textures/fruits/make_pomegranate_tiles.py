"""Make generated pomegranate textures periodic with smooth overlap crossfades."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('C:/Users/berk/.codex/generated_images/01a207f5-39a7-7f70-a7d3-6c183113a855')
FILES = {
    'pomegranate_skin': 'exec-13e37438-3d87-4f20-9d48-b9717fa05111.png',
    'pomegranate_flesh': 'exec-5abcea69-af9f-4807-8de0-c023fce5eab1.png',
}

def wrap_axis(a, axis, period=1152):
    # Overlap two translated copies. Sampling excludes a duplicated endpoint.
    a = np.moveaxis(a, axis, 0)
    overlap = a.shape[0] - period
    assert overlap > 1
    t = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
    w = (t*t*t*(t*(t*6-15)+10))[:, None, None]
    blend = a[period:] * (1-w) + a[:overlap] * w
    result = np.concatenate((blend, a[overlap:period]), axis=0)
    # Shift the blend midpoint onto the wrapping boundary for explicit QA.
    result = np.roll(result, -(overlap//2), axis=0)
    return np.moveaxis(result, 0, axis)

def metrics(a):
    a = a.astype(np.float32)
    results = {}
    for axis, label in ((1, 'left_right'), (0, 'top_bottom')):
        d = np.mean(np.abs(np.diff(a, axis=axis)), axis=2)
        edge = np.abs(np.take(a, 0, axis=axis)-np.take(a, -1, axis=axis))
        adjacent_mean = d.mean()
        edge_mean = edge.mean()
        results[label] = {'wrap_mean_difference': float(edge_mean),
                          'interior_mean_difference': float(adjacent_mean),
                          'ratio': float(edge_mean/adjacent_mean),
                          'duplicated_edge': bool(np.all(edge == 0))}
    return results

def main():
    qa = ROOT / 'tmp' / 'pomegranate_qa'
    qa.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, filename in FILES.items():
        original = np.asarray(Image.open(SOURCE / filename).convert('RGB'))
        wrapped = wrap_axis(wrap_axis(original.astype(np.float32), 1), 0)
        result = np.clip(np.rint(wrapped), 0, 255).astype(np.uint8)
        path = ROOT / 'textures' / 'fruits' / (name+'.png')
        Image.fromarray(result).save(path)
        # Read back the actual deliverable, not just the working array.
        with Image.open(path) as saved:
            assert saved.format == 'PNG' and saved.size == (1152, 1152)
            result = np.asarray(saved)
        checks = metrics(result)
        for check in checks.values():
            assert not check['duplicated_edge']
            assert check['ratio'] < 1.5, checks
        report[name] = {'size': [1152,1152], 'before': metrics(original), 'after': checks}
        preview = np.tile(result, (2,2,1))
        Image.fromarray(preview).resize((1152,1152), Image.Resampling.LANCZOS).save(qa/(name+'_2x2.png'))
    (qa/'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
