"""
Pure helpers for the BlenderProc defect generator.

Deliberately free of `blenderproc`/`bpy` so this logic (name matching, bbox
extraction, crop math, defect-parameter sampling) runs on CPU under pytest with
no Blender install. The BlenderProc entrypoint imports from here.
"""
from __future__ import annotations

import random
from typing import Optional

import numpy as np

# Defect kinds the generator knows how to place. Each gets its own segmentation
# category id (see defect_category_id) so its mask comes straight out of
# BlenderProc's segmentation pass.
DEFECT_TYPES = ("scratch", "ice_frost", "dirt", "dent_decal")

# Category-id layout: 0 = background, parts get 1..N, defects live in a high
# band so they never collide with part ids. NOTE: kept under 256 because
# BlenderProc stores the class segmap as uint8 when the scene has <256 objects,
# so ids >= 256 would wrap around (1000 -> 1000 % 256 = 232).
DEFECT_ID_BASE = 200


def resolve_part_name(blender_obj_name: str, schema_parts: list[str]) -> Optional[str]:
    """Map a Blender object name onto a schema part name.

    Blender appends ``.001`` etc. to duplicated objects and may differ in case,
    so ``Wing_Left.001`` must resolve to ``wing_left``. Returns None if nothing
    in `schema_parts` matches.
    """
    if not blender_obj_name:
        return None
    base = blender_obj_name.split(".")[0].strip().lower()
    parts_lower = {p.lower(): p for p in schema_parts}
    if base in parts_lower:
        return parts_lower[base]
    # Fall back to longest-prefix match (handles "wing_left_skin" -> "wing_left").
    candidates = [p for low, p in parts_lower.items() if base.startswith(low)]
    if candidates:
        return max(candidates, key=len)
    return None


def assign_category_ids(schema_parts: list[str]) -> dict[str, int]:
    """Stable part -> category_id map (1-based; 0 stays background)."""
    return {part: i + 1 for i, part in enumerate(schema_parts)}


def defect_category_id(defect_type: str) -> int:
    """Segmentation id for a defect kind, in the reserved high band."""
    if defect_type not in DEFECT_TYPES:
        raise ValueError(f"unknown defect type: {defect_type}")
    return DEFECT_ID_BASE + DEFECT_TYPES.index(defect_type)


def bbox_from_mask(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Tight (x0, y0, x1, y1) bounding box of nonzero pixels, x1/y1 exclusive.
    Returns None for an empty mask."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("mask must be 2D")
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def pad_and_clip_bbox(bbox: tuple[int, int, int, int], pad_frac: float,
                      width: int, height: int) -> tuple[int, int, int, int]:
    """Grow a bbox by `pad_frac` of its size on every side, then clamp to the
    image. Padding gives the anomaly model surrounding context, which PatchCore
    benefits from."""
    x0, y0, x1, y1 = bbox
    pad_x = int(round((x1 - x0) * pad_frac))
    pad_y = int(round((y1 - y0) * pad_frac))
    return (max(0, x0 - pad_x), max(0, y0 - pad_y),
            min(width, x1 + pad_x), min(height, y1 + pad_y))


def mask_area_frac(mask: np.ndarray) -> float:
    """Fraction of the frame covered by the mask (0..1)."""
    m = np.asarray(mask)
    if m.size == 0:
        return 0.0
    return float(np.count_nonzero(m) / m.size)


def should_keep_part_crop(part_mask: np.ndarray, min_area_frac: float) -> bool:
    """A part is worth cropping only if it occupies enough of the frame
    (mirrors schema.coverage.min_part_area_frac)."""
    return mask_area_frac(part_mask) >= min_area_frac


def sample_defect_params(rng: random.Random, allowed_types: list[str],
                         max_defects: int, min_defects: int = 1) -> list[dict]:
    """Sample a deterministic-per-seed list of defects to place on one part.

    Each entry: {type, scale, rot_z, severity}. Kept pure so the randomization
    is reproducible and testable independent of Blender.
    """
    if min_defects < 1 or max_defects < min_defects:
        raise ValueError("require 1 <= min_defects <= max_defects")
    if not allowed_types:
        raise ValueError("allowed_types must not be empty")
    for t in allowed_types:
        if t not in DEFECT_TYPES:
            raise ValueError(f"unknown defect type: {t}")

    n = rng.randint(min_defects, max_defects)
    out = []
    for _ in range(n):
        dtype = rng.choice(allowed_types)
        out.append({
            "type": dtype,
            # decal size as a fraction of the part's bounding sphere radius
            "scale": round(rng.uniform(0.04, 0.18), 4),
            "rot_z": round(rng.uniform(0.0, 6.2832), 4),
            # severity nudges opacity/contrast so we get faint scratches too —
            # important for the "catch even a small scratch" requirement.
            "severity": round(rng.uniform(0.25, 1.0), 4),
        })
    return out
