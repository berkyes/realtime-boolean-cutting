"""Fruit textures -> normal maps + 512x512 WebP for the page.

For every textures/fruits/<fruit>_<skin|flesh>.png (made by Codex):
  * derive a seamless normal map from it (height = the image's detail, FFT filtering so it still tiles),
  * downscale colour + normal to 512x512 (wrapped 3x3 first, so the edges still tile) and save as WebP in
    assets/textures/fruits/.
usage: python tools/make_fruit_maps.py
"""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "textures" / "fruits"
OUT = ROOT / "assets" / "textures" / "fruits"
OUT.mkdir(parents=True, exist_ok=True)
SIZE = 512
# per texture: (weights of fine / medium / broad relief, normal strength, invert height)
# invert = dark features are raised (e.g. nothing here) ; most fruit detail reads light = raised
RELIEF = {
    "orange_skin": ((0.35, 0.55, 0.10), 5.0, True),      # pores are dark pits
    "orange_flesh": ((0.40, 0.50, 0.10), 4.0, False),
    "kiwi_skin": ((0.70, 0.25, 0.05), 3.0, False),       # fine fuzz
    "kiwi_flesh": ((0.40, 0.50, 0.10), 3.0, False),
    "pomegranate_skin": ((0.35, 0.45, 0.20), 3.0, False),
    "pomegranate_flesh": ((0.25, 0.55, 0.20), 6.0, False),  # rounded arils
    # strawberry skin: the zoomed-in Codex close-up (about 2.5x bigger seeds than the first one), kept at 1024
    "strawberry_skin_closeup": ((0.30, 0.60, 0.10), 6.0, False),
    "strawberry_flesh": ((0.40, 0.50, 0.10), 3.0, False),
}
# source name -> (published name, size); anything not listed keeps its name at SIZE
PUBLISH = {"strawberry_skin_closeup": ("strawberry_skin", 1024)}


def blur(img, sigma):
    H, W = img.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    k = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * (fx * fx + fy * fy))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * k))


def norm01(x):
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


def normal_map(rgb, weights, strength, invert):
    L = 0.3 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    if invert:
        L = 1.0 - L
    s = rgb.shape[0] / 1024.0
    fine = norm01(L - blur(L, 1.5 * s))
    mid = norm01(blur(L, 1.5 * s) - blur(L, 10 * s))
    broad = norm01(blur(L, 10 * s) - blur(L, 60 * s))
    h = norm01(weights[0] * fine + weights[1] * mid + weights[2] * broad)
    dhdx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    dhdv = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * 0.5   # rows go down, v goes up (OpenGL / three.js)
    n = np.stack([-dhdx * strength, -dhdv * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


def resize_tile(arr_uint8, size):
    # wrap 3x3 first so the resampling filter sees the neighbours and the edges still tile
    big = Image.fromarray(np.tile(arr_uint8, (3, 3, 1))).resize((size * 3, size * 3), Image.Resampling.LANCZOS)
    return big.crop((size, size, 2 * size, 2 * size))


for name, (w, strength, inv) in RELIEF.items():
    out, size = PUBLISH.get(name, (name, SIZE))
    src = SRC / f"{name}.png"
    rgb8 = np.asarray(Image.open(src).convert("RGB"))
    resize_tile(rgb8, size).save(OUT / f"{out}.webp", "WEBP", quality=90, method=6)
    n = normal_map(rgb8.astype(np.float64) / 255.0, w, strength, inv)
    n8 = np.uint8(np.clip(np.rint((n * 0.5 + 0.5) * 255), 0, 255))
    small = np.asarray(resize_tile(n8, size), dtype=np.float64) / 255.0 * 2 - 1
    small /= np.linalg.norm(small, axis=-1, keepdims=True) + 1e-9
    Image.fromarray(np.uint8(np.clip(np.rint((small * 0.5 + 0.5) * 255), 0, 255))).save(OUT / f"{out}_normal.webp", "WEBP", quality=95, method=6)
    print(f"{name:24s} -> {out}.webp, {out}_normal.webp ({size}px)")
