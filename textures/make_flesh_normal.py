"""Derive a seamless height + normal map (OpenGL / Blender convention, +Y up)
from textures/watermelon_flesh.png so it lines up pixel-for-pixel with the albedo.

All filtering is done with FFT (periodic), so the output tiles exactly like the input.
"""
from pathlib import Path
import numpy as np
from PIL import Image

import sys

HERE = Path(__file__).resolve().parent
# usage: python make_flesh_normal.py [albedo_name] ; outputs <name>_normal.png / <name>_height.png
STEM = sys.argv[1] if len(sys.argv) > 1 else "watermelon_flesh"
SRC = HERE / f"{STEM}.png"
OUT_N = HERE / f"{STEM}_normal.png"
OUT_H = HERE / f"{STEM}_height.png"

a = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.float64) / 255.0
R, G, B = a[..., 0], a[..., 1], a[..., 2]
L = 0.3 * R + 0.59 * G + 0.11 * B
H, W = L.shape

fy = np.fft.fftfreq(H)[:, None]
fx = np.fft.fftfreq(W)[None, :]
f2 = fx * fx + fy * fy


def blur(img, sigma):
    """Periodic gaussian blur (sigma in pixels)."""
    k = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * f2)
    return np.real(np.fft.ifft2(np.fft.fft2(img) * k))


def norm01(x):
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


# --- seeds: dark, low-red pixels -> raised, rounded bumps sitting in a slight pit
seed = np.clip((0.62 - R) / 0.22, 0, 1)
seed = blur(seed, 1.2)
seed_dome = np.clip(blur(seed, 4.0), 0, 1) ** 0.8               # rounded, pillowy top
seed_pit = np.clip(blur(seed, 9.0) * 2.0 - seed_dome, 0, 1)      # shallow socket around

# --- flesh grain: crystalline cells + fibrous streaks from the albedo detail
fine = L - blur(L, 3.0)            # cell sparkle
mid = blur(L, 1.5) - blur(L, 12.0) # fibrous structure
grain = 0.55 * norm01(fine) + 0.45 * norm01(mid)
grain = grain * (1.0 - np.clip(seed * 3, 0, 1))                  # keep seeds smooth

height = 0.35 * grain + 1.0 * seed_dome - 0.35 * seed_pit
height = norm01(height)

# --- normal from periodic central differences
STRENGTH = 6.0
dhdx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
dhdv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5   # rows go down, v goes up
nx, ny, nz = -dhdx * STRENGTH, -dhdv * STRENGTH, np.ones_like(height)
inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
n = np.stack([nx * inv, ny * inv, nz * inv], axis=-1)

Image.fromarray(np.uint8(np.clip(np.rint((n * 0.5 + 0.5) * 255), 0, 255))).save(OUT_N)
Image.fromarray(np.uint16(np.rint(height * 65535))).save(OUT_H)
print({"normal": str(OUT_N), "height": str(OUT_H), "size": [W, H],
       "seed_px_pct": round(float((seed > 0.5).mean() * 100), 2)})
