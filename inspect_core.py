"""
Pure helpers for the Walkaround-AI inspection UI (no streamlit / no model libs),
so the visualization + decision logic is unit-testable on CPU.

The Streamlit app imports these; heavy libs (ultralytics, anomalib, cv2) are
imported lazily inside the app, not here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Part-name matching (seg class name  <->  anomaly model folder)
# ---------------------------------------------------------------------------
def normalize_part_name(name: str) -> str:
    """`Wing_Left.001` / `wing left` -> `wing_left` so seg class names line up
    with the model folder names."""
    return name.split(".")[0].strip().lower().replace(" ", "_").replace("-", "_")


def resolve_model_dir(class_name: str, available: list[str]) -> Optional[str]:
    """Return the model-folder name matching a detected class, or None."""
    norm = {normalize_part_name(d): d for d in available}
    return norm.get(normalize_part_name(class_name))


# ---------------------------------------------------------------------------
# Aircraft-input validation
# ---------------------------------------------------------------------------
def is_aircraft_image(num_parts_detected: int, covered_area_frac: float,
                      min_parts: int = 2, min_area_frac: float = 0.04) -> bool:
    """The seg model only knows Cessna parts, so if it finds several parts
    covering a real chunk of the frame, the input is an aircraft. A photo of a
    cat yields ~no detections -> rejected."""
    return num_parts_detected >= min_parts and covered_area_frac >= min_area_frac


# ---------------------------------------------------------------------------
# Threshold lookup
# ---------------------------------------------------------------------------
def threshold_for(part: str, thresholds: dict, default: float = 0.5) -> float:
    """Look up a calibrated per-part threshold (from anomaly_thresholds.yaml),
    matching on the normalized name; fall back to the file default."""
    table = thresholds.get("thresholds", {}) if thresholds else {}
    direct = table.get(part)
    if isinstance(direct, dict) and direct.get("threshold") is not None:
        return float(direct["threshold"])
    npart = normalize_part_name(part)
    for k, v in table.items():
        if normalize_part_name(k) == npart and isinstance(v, dict) and v.get("threshold") is not None:
            return float(v["threshold"])
    return float((thresholds or {}).get("default_threshold", default))


def verdict(score: float, threshold: float) -> str:
    return "DEFECT" if score >= threshold else "OK"


# ---------------------------------------------------------------------------
# Heatmap rendering
# ---------------------------------------------------------------------------
def normalize_map(a: np.ndarray) -> np.ndarray:
    """Scale an anomaly map to [0,1] for display (min-max)."""
    a = np.asarray(a, dtype=float)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    if hi - lo < 1e-9:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def colorize(norm01: np.ndarray) -> np.ndarray:
    """[0,1] map -> RGB uint8 heatmap (JET). Uses cv2 if present, else a simple
    blue->red ramp so this stays importable/testable without cv2."""
    n = np.clip(np.asarray(norm01, float), 0, 1)
    try:
        import cv2
        bgr = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        r = np.clip(1.5 - np.abs(4 * n - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * n - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * n - 1), 0, 1)
        return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def overlay_heatmap(base_rgb: np.ndarray, heat_rgb: np.ndarray,
                    weight: float = 0.45, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Alpha-blend a colored heatmap over the base image, optionally only inside
    `mask` (so the heatmap shows on the part, not the whole frame)."""
    base = base_rgb.astype(float)
    heat = heat_rgb.astype(float)
    blended = base * (1 - weight) + heat * weight
    if mask is not None:
        m = (np.asarray(mask) > 0)[..., None]
        out = np.where(m, blended, base)
    else:
        out = blended
    return np.clip(out, 0, 255).astype(np.uint8)


def summarize(results: list[dict]) -> dict:
    """results: list of {part, score, threshold, verdict}. Returns counts."""
    defects = [r for r in results if r.get("verdict") == "DEFECT"]
    return {
        "parts_inspected": len(results),
        "defects": len(defects),
        "clean": len(results) - len(defects),
        "defect_parts": [r["part"] for r in defects],
    }
