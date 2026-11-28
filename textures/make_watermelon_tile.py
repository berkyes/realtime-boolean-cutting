"""Make a wrapping tile using offset-and-crossfade, without duplicate endpoints."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

SOURCE = Path(r"C:\Users\berk\.codex\generated_images\01a20778-0d5a-7692-bf35-64764c5772b1\exec-da78e4d0-df1c-4f11-ad27-c48762881f6f.png")
DEST = Path(__file__).resolve().parent / "watermelon_flesh.png"

def wrap_axis(a, overlap, axis):
    # Offset the final strip by the new period and overlap the first strip.
    # At index zero the donor follows the last retained pixel naturally.
    # Pixel-center samples avoid duplicated endpoints in the periodic grid.
    a = np.moveaxis(a, axis, 0)
    period = len(a) - overlap
    out = a[:period].copy()
    t = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
    weight = (t * t * (3.0 - 2.0 * t))[:, None, None]
    out[:overlap] = a[period:] * (1.0 - weight) + a[:overlap] * weight
    return np.moveaxis(out, 0, axis)

def metrics(a):
    a = a.astype(np.float32)
    return {
        "horizontal_wrap_mean_difference": float(np.abs(a[:, 0] - a[:, -1]).mean()),
        "vertical_wrap_mean_difference": float(np.abs(a[0] - a[-1]).mean()),
        "horizontal_interior_mean_difference": float(np.abs(np.diff(a, axis=1)).mean()),
        "vertical_interior_mean_difference": float(np.abs(np.diff(a, axis=0)).mean()),
    }

source = np.asarray(Image.open(SOURCE).convert("RGB"), dtype=np.float32)
# These narrow 64px strips contain flesh only; all eleven seeds stay intact.
tile = wrap_axis(wrap_axis(source, 64, 1), 64, 0)
tile = np.clip(np.rint(tile), 0, 255).astype(np.uint8)
assert tile.shape[0] == tile.shape[1] and tile.shape[0] >= 1024
assert not np.array_equal(tile[0], tile[-1])
assert not np.array_equal(tile[:, 0], tile[:, -1])
Image.fromarray(tile).save(DEST)
assert np.array_equal(np.asarray(Image.open(DEST)), tile)
print(json.dumps({"path": str(DEST), "size": [tile.shape[1], tile.shape[0]],
                  "before": metrics(source), "after": metrics(tile)}, indent=2))
# Inspect a half-period offset: both wrap boundaries appear inside the image.
preview = np.roll(tile, (tile.shape[0] // 2, tile.shape[1] // 2), axis=(0, 1))
preview_path = DEST.parent.parent / "tmp" / "watermelon_wrap_check.png"
preview_path.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(preview).save(preview_path)
