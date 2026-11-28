"""Derive a seamless height + normal map (OpenGL / Blender convention, +Y up)
from textures/watermelon_rind.png so it lines up pixel-for-pixel with the skin albedo.

Watermelon skin is smooth and waxy, so the relief is subtle: fine pores/speckles,
the mottled light-green blotches slightly raised, and a gentle large-scale waviness.
All filtering is FFT-based (periodic), so the output tiles exactly like the input.
"""
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE / "watermelon_rind.png"
OUT_N = HERE / "watermelon_rind_normal.png"
OUT_H = HERE / "watermelon_rind_height.png"

a = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.float64) / 255.0
L = 0.3 * a[..., 0] + 0.59 * a[..., 1] + 0.11 * a[..., 2]
H, W = L.shape
fy = np.fft.fftfreq(H)[:, None]
fx = np.fft.fftfreq(W)[None, :]
f2 = fx * fx + fy * fy


def blur(img, sigma):
    k = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * f2)
    return np.real(np.fft.ifft2(np.fft.fft2(img) * k))


def norm01(x):
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


pores = norm01(L - blur(L, 1.5))                 # tiny speckles / pores
mottle = norm01(blur(L, 2.0) - blur(L, 14.0))    # light blotches sit slightly proud
wave = norm01(blur(L, 25.0) - blur(L, 90.0))     # soft, broad undulation

height = norm01(0.30 * pores + 0.50 * mottle + 0.20 * wave)

STRENGTH = 3.0
dhdx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
dhdv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5   # rows go down, v goes up
nx, ny, nz = -dhdx * STRENGTH, -dhdv * STRENGTH, np.ones_like(height)
inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
n = np.stack([nx * inv, ny * inv, nz * inv], axis=-1)

Image.fromarray(np.uint8(np.clip(np.rint((n * 0.5 + 0.5) * 255), 0, 255))).save(OUT_N)
Image.fromarray(np.uint16(np.rint(height * 65535))).save(OUT_H)
print({"normal": str(OUT_N), "height": str(OUT_H), "size": [W, H]})
