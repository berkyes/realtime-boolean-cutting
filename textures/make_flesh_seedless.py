"""Make a seed-free copy of textures/watermelon_flesh.png.

Each seed is patched with flesh copied from another, seed-free spot of the same
tile (periodic shift), with a feathered edge, so the grain detail is kept and the
result still tiles seamlessly. Output: textures/watermelon_flesh_seedless.png
"""
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE / "watermelon_flesh.png"
OUT = HERE / "watermelon_flesh_seedless.png"

a = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.float64) / 255.0
H, W, _ = a.shape
fy = np.fft.fftfreq(H)[:, None]
fx = np.fft.fftfreq(W)[None, :]
f2 = fx * fx + fy * fy


def blur(img, sigma):
    k = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * f2)
    return np.real(np.fft.ifft2(np.fft.fft2(img) * k))


R = a[..., 0]
seed = np.clip((0.62 - R) / 0.22, 0, 1)
# grow the mask so the pale seed tips and dark halos are covered too
hole = np.clip(blur((seed > 0.15).astype(float), 6.0) * 6.0, 0, 1)
patch_w = np.clip(blur(hole, 2.5) * 1.3, 0, 1)          # feathered blend weight

shifts = [(H // 3, W // 5), (H // 2 + 37, W // 3 + 11), (H // 5, W // 2 + 53),
          (2 * H // 3 + 7, 3 * W // 4), (H // 7, 2 * W // 3 + 29)]
fill = a.copy()
need = hole > 0.01
filled = np.zeros_like(need)
for dy, dx in shifts:
    src_ok = np.roll(hole, (dy, dx), axis=(0, 1)) < 0.01   # shifted source is seed-free
    take = need & ~filled & src_ok
    fill[take] = np.roll(a, (dy, dx), axis=(0, 1))[take]
    filled |= take
left = need & ~filled
if left.any():  # fallback: smooth flesh colour
    fill[left] = blur_flesh = np.stack([blur(a[..., c], 25) for c in range(3)], -1)[left]

out = a * (1 - patch_w[..., None]) + fill * patch_w[..., None]
Image.fromarray(np.uint8(np.clip(np.rint(out * 255), 0, 255))).save(OUT)
print({"out": str(OUT), "patched_pct": round(float(need.mean() * 100), 2),
       "unfilled_px": int(left.sum())})
