"""Make generated kiwi albedo images periodic using offset-and-crossfade."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('C:/Users/berk/.codex/generated_images/01a207f5-399b-7173-9e41-00b9dcae87e7')
SOURCES = {
    'kiwi_skin': 'exec-359d8045-7fd9-4163-ac86-d212a3c3a437.png',
    'kiwi_flesh': 'exec-697c817e-845d-4329-b80f-786616a95a21.png',
}


def crossfade_axis(pixels, axis):
    n = pixels.shape[axis]
    # Sample at pixel centers: opposite edges are adjacent, never duplicates.
    x = np.arange(n, dtype=np.float64) + 0.5
    distance = np.minimum(x, n - x)
    t = np.clip((distance - 24) / 168, 0, 1)
    smooth = t * t * t * (t * (6 * t - 15) + 10)
    shape = [1, 1, 1]
    shape[axis] = n
    weight = (1 - smooth).reshape(shape)
    shifted = np.roll(pixels, n // 2, axis=axis)
    result = pixels * (1 - weight) + shifted * weight
    # Boundary strips come directly from continuous interior source strips.
    for i in (0, 1, n - 2, n - 1):
        assert np.array_equal(np.take(result, i, axis=axis),
                              np.take(shifted, i, axis=axis))
    return result


def metrics(a):
    result = {}
    for axis, name in ((1, 'left_right'), (0, 'top_bottom')):
        seam = np.abs(np.take(a, 0, axis=axis) - np.take(a, -1, axis=axis))
        internal = np.abs(np.diff(a, axis=axis))
        result[name] = {'wrap_mean_difference': round(float(seam.mean()), 4),
                        'interior_mean_difference': round(float(internal.mean()), 4),
                        'duplicated_edge': bool(np.array_equal(np.take(a, 0, axis=axis),
                                                               np.take(a, -1, axis=axis)))}
    return result


for name, filename in SOURCES.items():
    im = Image.open(SOURCE / filename).convert('RGB')
    assert im.width == im.height and im.width >= 1024
    im = im.resize((1024, 1024), Image.Resampling.LANCZOS)
    original = np.asarray(im, dtype=np.float64)
    horizontal = crossfade_axis(original, 1)
    final = crossfade_axis(horizontal, 0)
    # Y blending commutes with X rolling, so both wrap strips still come
    # from actual neighboring interior source pixels after both passes.
    expected_x = np.roll(crossfade_axis(original, 0), 512, axis=1)
    assert np.array_equal(final[:, :2], expected_x[:, :2])
    assert np.array_equal(final[:, -2:], expected_x[:, -2:])
    final = np.clip(np.rint(final), 0, 255).astype(np.uint8)
    out = ROOT / 'textures' / 'fruits' / (name + '.png')
    Image.fromarray(final).save(out)
    check = np.asarray(Image.open(out), dtype=np.float64)
    report = metrics(check)
    assert all(not m['duplicated_edge'] for m in report.values())
    assert all(m['wrap_mean_difference'] < 1.6 * m['interior_mean_difference']
               for m in report.values())
    print(json.dumps({'path': str(out), 'size': [1024, 1024],
                      'before': metrics(original), 'after': report}))
    # Inspection preview is deliberately outside the final textures folder.
    preview = Image.fromarray(np.tile(final, (2, 2, 1)))
    preview.thumbnail((1280, 1280))
    preview_dir = ROOT / 'tmp' / 'kiwi_qa'
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview.save(preview_dir / (name + '_2x2.png'))
