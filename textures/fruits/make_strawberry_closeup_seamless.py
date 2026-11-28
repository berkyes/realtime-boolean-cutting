"""Make an image-generated strawberry texture wrap with a narrow offset crossfade."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image


def wrap_axis(a, overlap, axis):
    a = np.moveaxis(a, axis, 0)
    # Sample cell centers, not endpoints: never duplicate opposite border pixels.
    t = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
    t = t * t * (3 - 2 * t)
    t = t.reshape((-1,) + (1,) * (a.ndim - 1))
    crossfade = a[-overlap:] * (1 - t) + a[:overlap] * t
    periodic = np.concatenate((a[overlap:-overlap], crossfade), axis=0)
    # Place the crossfade inside the image so the saved border traverses intact
    # neighboring source pixels. The blend itself remains smoothly continuous.
    periodic = np.roll(periodic, periodic.shape[0] // 2, axis=0)
    return np.moveaxis(periodic, 0, axis)


source = Path(sys.argv[1])
destination = Path(__file__).with_name('strawberry_skin_closeup.png')
a = np.asarray(Image.open(source).convert('RGB'), dtype=np.float32)
assert a.shape[0] == a.shape[1] and a.shape[0] >= 1056
for axis in (1, 0):
    a = wrap_axis(a, 32, axis)
a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
Image.fromarray(a).save(destination)
b = a.astype(np.float32)
report = {'path': str(destination), 'size': [a.shape[1], a.shape[0]], 'overlap_pixels': 32}
for axis, name in ((1, 'left_right'), (0, 'top_bottom')):
    edge = np.abs(np.take(b, 0, axis=axis) - np.take(b, -1, axis=axis))
    interior = np.abs(np.diff(b, axis=axis))
    lines = interior.mean(axis=tuple(i for i in range(3) if i != axis))
    report[name] = {'wrap_step_mean': float(edge.mean()),
                    'interior_step_mean': float(interior.mean()),
                    'max_internal_line_step': float(lines.max()),
                    'duplicate_border': bool(np.array_equal(np.take(a, 0, axis=axis), np.take(a, -1, axis=axis)))}
    assert not report[name]['duplicate_border']
    assert edge.mean() < interior.mean() * 1.5
assert min(a.shape[:2]) >= 1024
qa = destination.parents[2] / 'tmp' / 'strawberry_closeup_qa'
qa.mkdir(parents=True, exist_ok=True)
(qa / 'verification.json').write_text(json.dumps(report, indent=2))
Image.fromarray(np.tile(a, (2, 2, 1))).resize((1600, 1600), Image.Resampling.LANCZOS).save(qa / 'repeat_preview.png')
print(json.dumps(report, indent=2))
