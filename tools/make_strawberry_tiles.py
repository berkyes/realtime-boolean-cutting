"""Finish built-in imagegen strawberry textures with periodic offset/crossfade.

Generation prompt set (built-in image_gen):
Shared: photorealistic square PBR albedo, flat orthographic top-down surface
filling every pixel, uniform cross-polarized diffuse illumination, seamless in
both directions, no shadows, gradients, vignette, glare, outline, background,
text, borders, or watermark.
Skin: bright red ripe strawberry skin with evenly distributed small yellow
achenes seated in shallow dimples, smooth fresh glossy material without glare,
fine natural surface detail, no leaves or stem.
Flesh: juicy red-pink cut strawberry flesh with fine fibrous cellular detail,
delicate elongated translucent cells and subtle lighter pink streaks; uniform
flesh throughout, no seeds, yellow specks, white core, skin, or central focus.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r'C:\Users\berk\.codex\generated_images\01a207f5-39b3-71c1-8020-d4ec3a21f8fa')
SOURCES = {
    'strawberry_skin': 'exec-279a1ae8-a441-4c6f-888a-bad3254105df.png',
    'strawberry_flesh': 'exec-18e1ff04-3f4b-49a5-819e-91dbb64d304a.png',
}


def crossfade(a, axis, overlap=128):
    """Overlap offset ends; the wrap joins consecutive original source pixels.

    Samples are pixel-centered and the last sample is never copied from the
    first. The removed overlap is the periodic offset, not a duplicated edge.
    """
    a = np.moveaxis(a, axis, 0)
    out = a[overlap:].copy()
    t = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
    t = (t*t*t*(t*(6*t-15)+10))[:, None, None]
    out[-overlap:] = a[-overlap:]*(1-t) + a[:overlap]*t
    return np.moveaxis(out, 0, axis)


def metrics(a):
    f = a.astype(np.float32)
    result = {}
    for axis, label in ((1, 'left_right'), (0, 'top_bottom')):
        v = np.moveaxis(f, axis, 0)
        seam = np.abs(v[0] - v[-1])
        neighboring = np.concatenate((np.abs(v[1:9]-v[:8]),
                                      np.abs(v[-8:]-v[-9:-1])), axis=0)
        interior = np.abs(np.diff(v, axis=0))
        result[label] = {
            'seam_mean': round(float(seam.mean()), 4),
            'nearby_mean': round(float(neighboring.mean()), 4),
            'interior_mean': round(float(interior.mean()), 4),
            'seam_p99': round(float(np.percentile(seam, 99)), 4),
            'duplicated_boundary': bool(np.array_equal(v[0], v[-1])),
        }
    return result


def main():
    destination = ROOT / 'textures' / 'fruits'
    preview_dir = ROOT / 'tmp' / 'strawberry_qa'
    destination.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for name, filename in SOURCES.items():
        original = np.asarray(Image.open(SOURCE / filename).convert('RGB'))
        a = original.astype(np.float32)
        for axis in (0, 1):
            a = crossfade(a, axis)
        a = np.uint8(np.clip(np.rint(a), 0, 255))
        # Resize on a repeated domain so the resampling filter wraps too.
        periodic = Image.fromarray(np.tile(a, (3, 3, 1)))
        periodic = periodic.resize((3072, 3072), Image.Resampling.LANCZOS)
        final = periodic.crop((1024, 1024, 2048, 2048))
        final.save(destination / (name + '.png'))
        saved = np.asarray(Image.open(destination / (name + '.png')))
        checks = metrics(saved)
        for value in checks.values():
            assert not value['duplicated_boundary']
            assert value['seam_mean'] <= 1.6 * value['nearby_mean']
        assert final.size == (1024, 1024)
        # A four-tile inspection image and a full-resolution offset seam view.
        tiled = Image.fromarray(np.tile(saved, (2, 2, 1)))
        tiled.resize((1280, 1280), Image.Resampling.LANCZOS).save(preview_dir / (name + '_repeat.png'))
        Image.fromarray(np.roll(saved, (512, 512), axis=(0, 1))).save(preview_dir / (name + '_offset.png'))
        reports.append({'path': str(destination / (name + '.png')),
                        'size': list(final.size), 'source_size': list(original.shape[:2]),
                        'before': metrics(original), 'after': checks})
    (preview_dir / 'verification.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
