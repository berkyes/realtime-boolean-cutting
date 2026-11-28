"""Downscale the watermelon textures to 512x512 WebP, keeping them seamless.

The tile is wrapped 3x3 before resizing and the centre is cropped, so the
resampling filter sees the wrapped neighbours and the edges still tile.
Normal maps are re-normalised after resizing and saved at higher quality.
Output: textures/512/<name>.webp
"""
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "512"
OUT.mkdir(exist_ok=True)
SIZE = 512
TEX = {
    "watermelon_rind": "color",
    "watermelon_rind_normal": "normal",
    "watermelon_flesh": "color",
    "watermelon_flesh_normal": "normal",
    "watermelon_flesh_seedless": "color",
    "watermelon_flesh_seedless_normal": "normal",
}

report = []
for name, kind in TEX.items():
    src = HERE / f"{name}.png"
    im = Image.open(src).convert("RGB")
    a = np.asarray(im)
    big = Image.fromarray(np.tile(a, (3, 3, 1)))
    big = big.resize((SIZE * 3, SIZE * 3), Image.Resampling.LANCZOS)
    small = big.crop((SIZE, SIZE, 2 * SIZE, 2 * SIZE))
    if kind == "normal":
        n = np.asarray(small, dtype=np.float64) / 255.0 * 2.0 - 1.0
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        small = Image.fromarray(np.uint8(np.clip(np.rint((n * 0.5 + 0.5) * 255), 0, 255)))
        q = 95
    else:
        q = 90
    dst = OUT / f"{name}.webp"
    small.save(dst, "WEBP", quality=q, method=6)
    report.append((dst.name, src.stat().st_size // 1024, dst.stat().st_size // 1024))

for n, before, after in report:
    print(f"{n:42s} {before:6d} KB -> {after:4d} KB")
print("total", sum(r[1] for r in report), "KB ->", sum(r[2] for r in report), "KB")
