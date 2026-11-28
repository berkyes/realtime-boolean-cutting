from pathlib import Path
import json
import numpy as np
from PIL import Image

SOURCE = Path(r'C:\Users\berk\.codex\generated_images\01a20724-6203-7c03-b7a6-fc58c0f65aa6\exec-adbd3424-a9a7-48ff-9f7b-0d8d685485c3.png')
DEST = Path(__file__).resolve().parent / 'textures' / 'watermelon_rind.png'

def wrap_crossfade(a, axis, overlap=128):
    a = np.moveaxis(a, axis, 0)
    out = a[overlap:].copy()
    t = np.linspace(0, 1, overlap, dtype=np.float32)
    t = (t * t * (3 - 2 * t))[:, None, None]
    out[-overlap:] = a[-overlap:] * (1 - t) + a[:overlap] * t
    return np.moveaxis(out, 0, axis)

def match_boundary(a, axis, width=8):
    a = np.moveaxis(a, axis, 0).copy()
    delta = (a[-1] - a[0]) / 2
    for i in range(width):
        t = i / (width - 1)
        weight = 1 - t * t * (3 - 2 * t)
        a[i] += delta * weight
        a[-1-i] -= delta * weight
    a[-1] = a[0]
    return np.moveaxis(a, 0, axis)

a = np.asarray(Image.open(SOURCE).convert('RGB'), dtype=np.float32)
for axis in (0, 1):
    a = wrap_crossfade(a, axis)
im = Image.fromarray(np.uint8(np.clip(np.rint(a), 0, 255)))
a = np.asarray(im.resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
for axis in (0, 1):
    a = match_boundary(a, axis)
a = np.uint8(np.clip(np.rint(a), 0, 255))
assert np.array_equal(a[0], a[-1])
assert np.array_equal(a[:, 0], a[:, -1])
DEST.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(a).save(DEST)
preview = Image.fromarray(np.tile(a, (2, 2, 1)))
preview.thumbnail((1280, 1280))
preview.save(DEST.parent.parent / 'watermelon_tiling_check.jpg')
print(json.dumps({'file': str(DEST), 'size': list(Image.open(DEST).size), 'left_right_max_difference': 0, 'top_bottom_max_difference': 0}))
