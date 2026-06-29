"""
2D defect synthesis for aircraft-part crops.

Takes CLEAN part crops and paints on realistic synthetic defects (scratch, ice/
frost, dirt) together with a pixel-exact binary mask. This is the DRAEM/CutPaste
family of synthetic-anomaly generation: defects are composited in image space, so
the mask is exact (we draw it) and the result is fully controllable and testable
without Blender.

Each defect function returns (defected_img_uint8, mask_uint8) where mask is 0/255.

CLI:
    python synth_defects_2d.py \
        --normal-root data/anomaly/val/normal \
        --out-root    data/anomaly/val \
        --types scratch,ice_frost,dirt \
        --per-image 1 --keep-clean-copy

Layout produced (what calibrate_thresholds.py consumes):
    <out-root>/defect/<part>/<name>.png
    <out-root>/defect_masks/<part>/<name>.png
    (normal crops stay where they are under <normal-root>)
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # keep pure helpers importable without cv2 present
    cv2 = None
from scipy.ndimage import gaussian_filter, zoom

DEFECT_TYPES = ("scratch", "ice_frost", "dirt")


# ---------------------------------------------------------------------------
# Noise helpers
# ---------------------------------------------------------------------------
def smooth_noise(h: int, w: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    """A smooth [0,1] noise field: random low-res grid upsampled with cubic
    interpolation. `scale` ~ feature size in pixels (bigger => blobbier)."""
    sh, sw = max(2, int(h / scale)), max(2, int(w / scale))
    small = rng.random((sh, sw))
    field = zoom(small, (h / sh, w / sw), order=3)
    field = field[:h, :w]
    span = field.max() - field.min()
    return (field - field.min()) / (span + 1e-9)


def feather(mask01: np.ndarray, sigma: float) -> np.ndarray:
    """Soften edges of a [0,1] map so composites don't have hard borders."""
    return np.clip(gaussian_filter(mask01.astype(np.float32), sigma), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Compositing
# ---------------------------------------------------------------------------
def _composite(img: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """alpha-blend a color (HxWx3 or 3,) over img using per-pixel alpha (HxW)."""
    a = alpha[..., None]
    out = img.astype(np.float32) * (1 - a) + np.asarray(color, np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def _mask_from_alpha(alpha: np.ndarray, thresh: float = 0.10) -> np.ndarray:
    return ((alpha >= thresh) * 255).astype(np.uint8)


def _rand_center(h: int, w: int, rng: np.random.Generator) -> tuple[int, int]:
    """A random-ish center that is safe even for tiny crops (avoids
    rng.integers(low, high) with high <= low)."""
    cy = int(rng.integers(h // 4, 3 * h // 4)) if 3 * h // 4 > h // 4 else h // 2
    cx = int(rng.integers(w // 4, 3 * w // 4)) if 3 * w // 4 > w // 4 else w // 2
    return cy, cx


def _rand_center(h: int, w: int, rng: np.random.Generator) -> tuple[int, int]:
    """Pick a point in the central region, robust to very small crops."""
    cy = int(rng.integers(h // 4, 3 * h // 4)) if h >= 4 else h // 2
    cx = int(rng.integers(w // 4, 3 * w // 4)) if w >= 4 else w // 2
    return cy, cx


def part_region(img: np.ndarray, thresh: int = 12) -> np.ndarray:
    """Boolean map of the actual part pixels. Our crops put the segmented part on
    a black background, so 'part' = anything that isn't near-black. Defects must
    stay inside this region."""
    return img.max(axis=2) > thresh


# ---------------------------------------------------------------------------
# Defect generators  (each returns (img_uint8, mask_uint8))
# ---------------------------------------------------------------------------
def add_scratch(img: np.ndarray, rng: np.random.Generator, severity: float = 1.0,
                region: np.ndarray | None = None):
    """Thin, slightly curved scratch(es): a dark core with a bright lip, the way
    a real scratch through paint catches light. Severity scales visibility, so
    we also produce faint scratches."""
    h, w = img.shape[:2]
    alpha = np.zeros((h, w), np.float32)
    bright = np.zeros((h, w), np.float32)
    n = int(rng.integers(1, 4))
    for _ in range(n):
        # Random curved polyline via a few control points.
        x0, y0 = rng.integers(0, w), rng.integers(0, h)
        length = rng.uniform(0.25, 0.8) * max(h, w)
        ang = rng.uniform(0, 2 * np.pi)
        steps = 24
        pts = []
        x, y = float(x0), float(y0)
        for s in range(steps):
            ang += rng.uniform(-0.25, 0.25)  # gentle wander
            x += np.cos(ang) * length / steps
            y += np.sin(ang) * length / steps
            pts.append([int(round(x)), int(round(y))])
        pts = np.array(pts, np.int32).reshape(-1, 1, 2)
        thick = int(rng.integers(1, 3))
        core = np.zeros((h, w), np.float32)
        cv2.polylines(core, [pts], False, 1.0, thickness=thick, lineType=cv2.LINE_AA)
        lip = np.zeros((h, w), np.float32)
        cv2.polylines(lip, [pts], False, 1.0, thickness=thick + 1, lineType=cv2.LINE_AA)
        alpha = np.maximum(alpha, core)
        bright = np.maximum(bright, np.clip(lip - core, 0, 1))

    alpha = feather(alpha, 0.4) * (0.45 + 0.55 * severity)
    bright = feather(bright, 0.5) * 0.5 * severity
    if region is not None:  # keep the scratch on the part, not the black bg
        alpha *= region
        bright *= region
    out = _composite(img, np.array([25, 25, 28]), alpha)          # dark core
    out = _composite(out, np.array([235, 235, 235]), bright)      # bright lip
    mask = _mask_from_alpha(np.maximum(alpha, bright), 0.08)
    return out, mask


def add_ice_frost(img: np.ndarray, rng: np.random.Generator, severity: float = 1.0,
                  region: np.ndarray | None = None):
    """Irregular translucent white-blue frost patch localized to one region."""
    h, w = img.shape[:2]
    noise = smooth_noise(h, w, scale=rng.uniform(18, 40), rng=rng)
    # Localize to a soft circular region so frost doesn't cover the whole crop.
    cy, cx = _rand_center(h, w, rng)
    yy, xx = np.mgrid[0:h, 0:w]
    rad = rng.uniform(0.18, 0.38) * max(h, w)
    reg = np.clip(1 - ((yy - cy) ** 2 + (xx - cx) ** 2) / (rad ** 2), 0, 1)
    field = noise * reg
    thr = np.quantile(field[field > 0], 1 - (0.35 + 0.5 * severity)) if (field > 0).any() else 1.0
    alpha = feather(np.clip((field - thr) / (field.max() - thr + 1e-9), 0, 1), 1.0)
    alpha *= 0.55 + 0.4 * severity
    if region is not None:
        alpha *= region
    out = _composite(img, np.array([225, 235, 248]), alpha)  # white-blue frost
    return out, _mask_from_alpha(alpha, 0.12)


def add_dirt(img: np.ndarray, rng: np.random.Generator, severity: float = 1.0,
             region: np.ndarray | None = None):
    """Soft diffuse dark grime smudge, low opacity, very feathered."""
    h, w = img.shape[:2]
    noise = smooth_noise(h, w, scale=rng.uniform(30, 60), rng=rng)
    cy, cx = _rand_center(h, w, rng)
    yy, xx = np.mgrid[0:h, 0:w]
    rad = rng.uniform(0.2, 0.4) * max(h, w)
    reg = np.clip(1 - ((yy - cy) ** 2 + (xx - cx) ** 2) / (rad ** 2), 0, 1)
    alpha = feather(noise * reg, 2.0)
    alpha = np.clip((alpha - 0.3) / 0.7, 0, 1) * (0.35 + 0.40 * severity)  # visible grime
    if region is not None:
        alpha *= region
    out = _composite(img, np.array([45, 38, 30]), alpha)  # dark brown grime
    return out, _mask_from_alpha(alpha, 0.06)


_GENERATORS = {"scratch": add_scratch, "ice_frost": add_ice_frost, "dirt": add_dirt}


def synthesize(img: np.ndarray, defect_type: str, rng: np.random.Generator,
               severity: float | None = None):
    """Dispatch to one defect generator. Severity defaults to a random value in
    [0.3, 1.0] so the dataset contains subtle defects too. Defects are confined
    to the part (non-black) pixels."""
    if defect_type not in _GENERATORS:
        raise ValueError(f"unknown defect type: {defect_type}")
    if severity is None:
        severity = float(rng.uniform(0.5, 1.0))  # avoid near-invisible defects that collapse recall
    region = part_region(img).astype(np.float32)
    return _GENERATORS[defect_type](img, rng, severity, region)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _run_cli():
    import argparse
    from pathlib import Path
    from PIL import Image

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--normal-root", type=Path, required=True,
                   help="Root with clean crops, one subfolder per part")
    p.add_argument("--out-root", type=Path, required=True,
                   help="Writes <out>/defect/<part> and <out>/defect_masks/<part>")
    p.add_argument("--types", default="scratch,ice_frost,dirt")
    p.add_argument("--per-image", type=int, default=1,
                   help="How many defect variants to make from each clean crop")
    p.add_argument("--classes", default=None,
                   help="Comma-separated subset of part folders to process (default: all)")
    p.add_argument("--max-per-part", type=int, default=0,
                   help="Cap clean crops processed per part (0 = no cap). Good for quick tests.")
    p.add_argument("--min-size", type=int, default=16,
                   help="Skip crops whose shorter side is below this many pixels.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    types = [t.strip() for t in args.types.split(",") if t.strip()]
    wanted = set(args.classes.split(",")) if args.classes else None
    rng = np.random.default_rng(args.seed)
    n_made = 0
    n_skipped = 0
    part_dirs = sorted(d for d in args.normal_root.iterdir() if d.is_dir())
    if wanted is not None:
        part_dirs = [d for d in part_dirs if d.name in wanted]
    if not part_dirs:
        raise SystemExit(f"No matching part folders under {args.normal_root}")
    for part_dir in part_dirs:
        part = part_dir.name
        (args.out_root / "defect" / part).mkdir(parents=True, exist_ok=True)
        (args.out_root / "defect_masks" / part).mkdir(parents=True, exist_ok=True)
        imgs = sorted(f for f in part_dir.iterdir()
                      if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if args.max_per_part > 0:
            imgs = imgs[:args.max_per_part]
        for f in imgs:
            img = np.asarray(Image.open(f).convert("RGB"))
            if min(img.shape[:2]) < args.min_size:
                n_skipped += 1
                continue
            for k in range(args.per_image):
                dtype = types[int(rng.integers(0, len(types)))]
                out, mask = synthesize(img, dtype, rng)
                stem = f"{f.stem}_{dtype}_{k}"
                Image.fromarray(out).save(args.out_root / "defect" / part / f"{stem}.png")
                Image.fromarray(mask).save(args.out_root / "defect_masks" / part / f"{stem}.png")
                n_made += 1
        print(f"  {part:<24} clean={len(imgs)} defects={len(imgs) * args.per_image}")
    print(f"\nSynthesized {n_made} defect crops -> {args.out_root}/defect "
          f"(skipped {n_skipped} crops smaller than {args.min_size}px)")


if __name__ == "__main__":
    _run_cli()
