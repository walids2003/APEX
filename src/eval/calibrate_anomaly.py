"""
TRACK 4b — Calibrate per-part anomaly thresholds + report AUROC.

After sorting patches into good/ and defect/ and training PatchCore models,
run this to (a) measure how well each part model separates healthy vs damaged
(AUROC — your headline anomaly metric) and (b) pick a per-part threshold
(max Youden's J = TPR - FPR) written to models/anomaly/thresholds.yaml.
The pipeline auto-loads that file; schema's score_threshold is only a fallback.

  python src/eval/calibrate_anomaly.py
  python src/eval/calibrate_anomaly.py --parts propeller wing_left

Honest-eval rule: defect/ patches were NEVER used in training (PatchCore fits
on good/ only), so this is a legitimate held-out evaluation — say so in the
report. If a part has <10 defect patches, the AUROC is noisy; mark it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from anomaly.anomaly import MODEL_DIR, PATCH_DIR, AnomalyScorer  # noqa: E402
from utils.common import load_schema  # noqa: E402

THRESHOLDS_PATH = MODEL_DIR / "thresholds.yaml"
MIN_DEFECT_FOR_TRUST = 10


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney). No sklearn dependency needed."""
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    for s in np.unique(scores):
        mask = scores == s
        ranks[mask] = ranks[mask].mean()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
    """Threshold maximizing Youden's J; returns (thr, tpr, fpr) at that point."""
    best = (0.5, 0.0, 1.0)
    best_j = -1.0
    for thr in np.unique(scores):
        pred = scores >= thr
        tp = float(((pred == 1) & (labels == 1)).sum())
        fp = float(((pred == 1) & (labels == 0)).sum())
        tpr = tp / max(1, labels.sum())
        fpr = fp / max(1, (labels == 0).sum())
        j = tpr - fpr
        if j > best_j:
            best_j, best = j, (float(thr), tpr, fpr)
    return best


def score_folder(scorer: AnomalyScorer, part: str, folder: Path) -> list[float]:
    out = []
    for p in sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        s, _ = scorer.score(part, img)
        if s >= 0:
            out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=None,
                    help="default: all parts_with_models from schema")
    args = ap.parse_args()

    schema = load_schema()
    parts = args.parts or schema.anomaly_cfg["parts_with_models"]
    scorer = AnomalyScorer()
    thresholds: dict[str, float] = {}

    print(f"{'part':>24s} | {'AUROC':>6s} | {'thr':>5s} | {'TPR':>5s} | {'FPR':>5s} | n_good/n_defect")
    print("-" * 80)
    for part in parts:
        good_dir, defect_dir = PATCH_DIR / part / "good", PATCH_DIR / part / "defect"
        if not good_dir.exists() or not defect_dir.exists():
            print(f"{part:>24s} | missing good/ or defect/ folder — skipped")
            continue
        good = score_folder(scorer, part, good_dir)
        defect = score_folder(scorer, part, defect_dir)
        if not good or not defect:
            print(f"{part:>24s} | no scored patches (model trained?) — skipped")
            continue
        scores = np.array(good + defect)
        labels = np.array([0] * len(good) + [1] * len(defect))
        roc = auroc(labels, scores)
        thr, tpr, fpr = best_threshold(labels, scores)
        flag = "" if len(defect) >= MIN_DEFECT_FOR_TRUST else "  (<10 defects: noisy!)"
        print(f"{part:>24s} | {roc:6.3f} | {thr:5.2f} | {tpr:5.2f} | {fpr:5.2f} "
              f"| {len(good)}/{len(defect)}{flag}")
        thresholds[part] = round(thr, 4)

    if thresholds:
        THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        THRESHOLDS_PATH.write_text(yaml.safe_dump(thresholds))
        print(f"\nPer-part thresholds -> {THRESHOLDS_PATH} (pipeline auto-loads it)")
    else:
        print("\nNothing calibrated — train models and sort patches first.")


if __name__ == "__main__":
    main()
