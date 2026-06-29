#!/usr/bin/env python3
"""
Calibrate a per-part anomaly-score threshold for each trained PatchCore model.

WHY THIS EXISTS
---------------
Training (train_patchcore_per_class.py) is done: every part has an exported
model.pt. But schema.yaml still carries a single placeholder:

    anomaly:
      score_threshold: 0.5   # calibrate per-part after training!

A single global threshold cannot work: anomalib's TorchInferencer returns a
`pred_score` that is normalized *per model*, so 0.5 means something different
for `propeller` than for `fuselage`. The result is either missed scratches
(threshold too high for that part) or everything flagged (threshold too low).

This script computes one threshold PER PART, using that part's own model, and
writes them to a separate file (configs/anomaly_thresholds.yaml) so schema.yaml
stays the single source of truth for *labels*, and this file is the calibration
*output* that inference reads.

EXPECTED DIRECTORY LAYOUT
-------------------------
models-root/                 (e.g. models/patchcore)
    propeller/.../weights/torch/model.pt
    fuselage/.../weights/torch/model.pt
    ...
normal-root/                 held-out NORMAL crops, one subfolder per part
    propeller/*.png
    fuselage/*.png
    ...
anomaly-root/                DEFECT crops, one subfolder per part   (OPTIONAL)
    propeller/*.png          (scratch / ice / dent crops of the propeller)
    fuselage/*.png
    ...

A part with a model + normal crops + anomaly crops  -> calibrated against real defects.
A part with a model + normal crops but NO anomaly crops -> percentile fallback (warned).

THRESHOLD POLICIES
------------------
  recall      (default) lowest false-positive threshold that still catches
              >= --target-recall of the defect crops. Best when "do not miss a
              scratch" is the priority. Requires anomaly crops.
  f1          threshold maximizing F1 over normal+anomaly. Balanced. Requires
              anomaly crops. Ties broken toward higher recall.
  percentile  --normal-percentile of the normal-only score distribution. Used
              automatically as a fallback for parts that have no anomaly crops.

USAGE
-----
    python calibrate_thresholds.py \
        --models-root  models/patchcore \
        --normal-root  data/anomaly/val/normal \
        --anomaly-root data/anomaly/val/defect \
        --schema       configs/schema.yaml \
        --out          configs/anomaly_thresholds.yaml \
        --policy recall --target-recall 0.95 --normal-percentile 99
"""
import argparse
import math
import os
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


# ---------------------------------------------------------------------------
# Pure threshold-selection logic (no anomalib / no GPU -> unit-testable)
# ---------------------------------------------------------------------------
def select_threshold_by_recall(anomaly_scores: np.ndarray, target_recall: float) -> float:
    """Highest threshold `t` (decision: score >= t -> anomaly) such that at
    least `target_recall` of the anomaly scores are caught.

    Highest valid threshold => fewest false positives among thresholds that
    still meet the recall target. This is the "don't miss a scratch" policy.
    """
    a = np.sort(np.asarray(anomaly_scores, dtype=float))  # ascending
    n = a.size
    if n == 0:
        raise ValueError("recall policy needs at least one anomaly score")
    if not (0.0 < target_recall <= 1.0):
        raise ValueError("target_recall must be in (0, 1]")
    # Number of defects we must catch (round up so 0.95*20 -> 19, not 18).
    k = math.ceil(target_recall * n)
    k = min(max(k, 1), n)
    # k-th largest value; choosing t here catches the top-k highest-scoring
    # defects, i.e. recall >= k/n >= target_recall.
    return float(a[n - k])


def select_threshold_by_f1(normal_scores: np.ndarray, anomaly_scores: np.ndarray) -> float:
    """Threshold maximizing F1 over the combined normal/anomaly scores.
    Ties are broken toward the *lower* threshold (higher recall)."""
    normal = np.asarray(normal_scores, dtype=float)
    anomaly = np.asarray(anomaly_scores, dtype=float)
    if anomaly.size == 0:
        raise ValueError("f1 policy needs at least one anomaly score")
    candidates = np.unique(np.concatenate([normal, anomaly]))
    best_t, best_f1 = float(candidates[0]), -1.0
    for t in candidates:
        m = evaluate_threshold(normal, anomaly, float(t))
        f1 = m["f1"]
        # Strictly greater so the first (lowest) threshold wins ties.
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def select_threshold_by_percentile(normal_scores: np.ndarray, percentile: float) -> float:
    """Fallback for parts with no defect data: a high percentile of the
    NORMAL score distribution. Anything scoring above the bulk of normals is
    treated as suspect."""
    normal = np.asarray(normal_scores, dtype=float)
    if normal.size == 0:
        raise ValueError("percentile policy needs at least one normal score")
    if not (0.0 <= percentile <= 100.0):
        raise ValueError("percentile must be in [0, 100]")
    return float(np.percentile(normal, percentile))


def evaluate_threshold(normal_scores: np.ndarray, anomaly_scores: np.ndarray,
                       threshold: float) -> dict:
    """Confusion-matrix metrics for `score >= threshold -> anomaly`.
    Robust to either group being empty (those metrics become NaN)."""
    normal = np.asarray(normal_scores, dtype=float)
    anomaly = np.asarray(anomaly_scores, dtype=float)

    tp = int(np.count_nonzero(anomaly >= threshold))
    fn = int(np.count_nonzero(anomaly < threshold))
    fp = int(np.count_nonzero(normal >= threshold))
    tn = int(np.count_nonzero(normal < threshold))

    recall = tp / (tp + fn) if (tp + fn) else float("nan")      # defect detection rate
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")         # false-alarm rate on normals
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    if math.isnan(recall) or math.isnan(precision) or (precision + recall) == 0:
        f1 = 0.0 if (tp + fp + fn) else float("nan")
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "threshold": float(threshold),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": recall, "fpr": fpr, "precision": precision, "f1": f1,
        "n_normal": int(normal.size), "n_anomaly": int(anomaly.size),
    }


def safe_auroc(normal_scores: np.ndarray, anomaly_scores: np.ndarray) -> Optional[float]:
    """Image-level ROC-AUC, or None if it cannot be computed (needs both
    classes present and sklearn available)."""
    normal = np.asarray(normal_scores, dtype=float)
    anomaly = np.asarray(anomaly_scores, dtype=float)
    if normal.size == 0 or anomaly.size == 0:
        return None
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return None
    y = np.concatenate([np.zeros(normal.size), np.ones(anomaly.size)])
    s = np.concatenate([normal, anomaly])
    if not np.isfinite(s).all():
        return None
    return float(roc_auc_score(y, s))


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class PartResult:
    part: str
    status: str
    policy_used: Optional[str] = None
    threshold: Optional[float] = None
    auroc: Optional[float] = None
    metrics: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# I/O + scoring (anomalib imported lazily so the pure logic above stays testable)
# ---------------------------------------------------------------------------
def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)


def find_model_path(class_dir: Path) -> Optional[Path]:
    """Locate the exported torch model under a class directory. Prefers the
    canonical weights/torch/model.pt, else falls back to any model.pt."""
    preferred = list(class_dir.glob("**/weights/torch/model.pt"))
    if preferred:
        return sorted(preferred)[0]
    any_pt = list(class_dir.glob("**/model.pt"))
    return sorted(any_pt)[0] if any_pt else None


def _to_float_score(pred) -> float:
    """Extract a scalar image-level score from an anomalib prediction, which
    may expose pred_score as a python float, numpy array, or torch tensor."""
    score = getattr(pred, "pred_score", pred)
    if hasattr(score, "detach"):          # torch tensor
        score = score.detach().cpu().numpy()
    arr = np.asarray(score, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("prediction returned an empty pred_score")
    return float(arr[0])


def make_inferencer(model_path: Path, device: str):
    """Load one exported PatchCore model. anomalib imported here (not at module
    load) so the threshold math stays unit-testable without anomalib/GPU."""
    os.environ.setdefault("TRUST_REMOTE_CODE", "1")
    from anomalib.deploy import TorchInferencer
    return TorchInferencer(path=str(model_path), device=device)


def score_with(inferencer, image_paths: list[Path], part: str) -> np.ndarray:
    """Score images with an already-loaded inferencer; skip unreadable ones."""
    scores, n_bad = [], 0
    for img in image_paths:
        try:
            scores.append(_to_float_score(inferencer.predict(image=str(img))))
        except Exception as e:  # one odd crop must not kill the whole part
            n_bad += 1
            if n_bad <= 3:
                print(f"    skipped {img.name}: {type(e).__name__}: {e}")
    if n_bad:
        print(f"    ({n_bad} image(s) skipped for {part})")
    return np.asarray(scores, dtype=float)


def free_inferencer(inferencer) -> None:
    """Release GPU memory so 25 sequential models don't accumulate into an OOM."""
    try:
        import gc
        import torch
        del inferencer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def load_schema_parts_with_models(schema_path: Path) -> Optional[list[str]]:
    """Return anomaly.parts_with_models from schema.yaml, or None if absent."""
    if not schema_path or not schema_path.exists():
        return None
    import yaml
    with open(schema_path) as fh:
        schema = yaml.safe_load(fh) or {}
    return (schema.get("anomaly") or {}).get("parts_with_models")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def calibrate_part(part: str, model_path: Path, normal_dir: Path,
                   anomaly_dir: Optional[Path], args) -> PartResult:
    res = PartResult(part=part, status="?")

    normal_imgs = list_images(normal_dir)
    anomaly_imgs = list_images(anomaly_dir) if anomaly_dir else []

    if not normal_imgs:
        res.status = f"SKIPPED (no normal crops in {normal_dir})"
        return res

    # Load the model ONCE per part (was twice), score both sets, then free the
    # GPU. Re-loading 25x2 models on a small GPU without freeing causes the
    # intermittent, late-in-the-run OOM failures.
    inferencer = make_inferencer(model_path, args.device)
    try:
        normal_scores = score_with(inferencer, normal_imgs, part)
        anomaly_scores = (score_with(inferencer, anomaly_imgs, part)
                          if anomaly_imgs else np.asarray([], dtype=float))
    finally:
        free_inferencer(inferencer)

    # Drop any non-finite scores defensively rather than poisoning the stats.
    normal_scores = normal_scores[np.isfinite(normal_scores)]
    anomaly_scores = anomaly_scores[np.isfinite(anomaly_scores)]

    res.auroc = safe_auroc(normal_scores, anomaly_scores)

    have_anomaly = anomaly_scores.size > 0
    policy = args.policy
    if policy in ("recall", "f1") and not have_anomaly:
        res.warnings.append(
            f"no anomaly crops -> falling back to percentile@{args.normal_percentile}"
        )
        policy = "percentile"

    if policy == "recall":
        thr = select_threshold_by_recall(anomaly_scores, args.target_recall)
    elif policy == "f1":
        thr = select_threshold_by_f1(normal_scores, anomaly_scores)
    elif policy == "percentile":
        thr = select_threshold_by_percentile(normal_scores, args.normal_percentile)
    else:
        res.status = f"FAILED (unknown policy {policy})"
        return res

    res.policy_used = policy
    res.threshold = thr
    res.metrics = evaluate_threshold(normal_scores, anomaly_scores, thr)
    res.status = "OK"

    # Loud warning if a "calibrated" part still misses defects badly.
    if have_anomaly and not math.isnan(res.metrics["recall"]) and res.metrics["recall"] < 0.80:
        res.warnings.append(f"low recall {res.metrics['recall']:.2f} at chosen threshold")
    return res


def write_outputs(results: list[PartResult], args) -> None:
    import yaml
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "_meta": {
            "policy": args.policy,
            "target_recall": args.target_recall,
            "normal_percentile": args.normal_percentile,
            "note": "Generated by calibrate_thresholds.py. Inference should read"
                    " thresholds[<part>]; fall back to default_threshold if absent.",
        },
        "default_threshold": args.default_threshold,
        "thresholds": {
            r.part: {
                "threshold": r.threshold,
                "policy": r.policy_used,
                "auroc": r.auroc,
                "recall": r.metrics.get("recall"),
                "fpr": r.metrics.get("fpr"),
                "n_normal": r.metrics.get("n_normal"),
                "n_anomaly": r.metrics.get("n_anomaly"),
            }
            for r in results if r.status == "OK"
        },
    }
    with open(out, "w") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
    print(f"\nWrote {len([r for r in results if r.status == 'OK'])} thresholds -> {out}")

    if args.report:
        report = Path(args.report).expanduser().resolve()
        report.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Anomaly threshold calibration report", "",
                 f"- policy: `{args.policy}`  target_recall: `{args.target_recall}`"
                 f"  normal_percentile: `{args.normal_percentile}`", "",
                 "| part | status | policy | thr | AUROC | recall | FPR | n_norm | n_anom | warnings |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for r in results:
            m = r.metrics

            def f(x, p=3):
                return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"
            lines.append(
                f"| {r.part} | {r.status.split()[0]} | {r.policy_used or '—'} | "
                f"{f(r.threshold)} | {f(r.auroc)} | {f(m.get('recall'))} | {f(m.get('fpr'))} | "
                f"{m.get('n_normal','—')} | {m.get('n_anomaly','—')} | "
                f"{'; '.join(r.warnings) or '—'} |"
            )
        report.write_text("\n".join(lines) + "\n")
        print(f"Wrote report -> {report}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models-root", type=Path, required=True,
                   help="Root with one subfolder per part, each containing model.pt")
    p.add_argument("--normal-root", type=Path, required=True,
                   help="Root with one subfolder per part of held-out NORMAL crops")
    p.add_argument("--anomaly-root", type=Path, default=None,
                   help="Root with one subfolder per part of DEFECT crops (optional)")
    p.add_argument("--schema", type=Path, default=None,
                   help="schema.yaml; if given, only parts in anomaly.parts_with_models are calibrated")
    p.add_argument("--out", type=Path, default=Path("configs/anomaly_thresholds.yaml"))
    p.add_argument("--report", type=Path, default=None, help="Optional markdown report path")
    p.add_argument("--policy", choices=["recall", "f1", "percentile"], default="recall")
    p.add_argument("--target-recall", type=float, default=0.95)
    p.add_argument("--normal-percentile", type=float, default=99.0)
    p.add_argument("--default-threshold", type=float, default=0.5,
                   help="Written to output as fallback for uncalibrated parts")
    p.add_argument("--device", default="auto", help="'auto', 'cpu', 'cuda', or 'gpu'")
    p.add_argument("--classes", default=None, help="Comma-separated subset of parts")
    args = p.parse_args()

    models_root = args.models_root.expanduser().resolve()
    if not models_root.exists():
        sys.exit(f"models-root not found: {models_root}")

    class_dirs = sorted(d for d in models_root.iterdir() if d.is_dir())
    allowed = load_schema_parts_with_models(args.schema)
    if allowed is not None:
        allowed_set = set(allowed)
        class_dirs = [d for d in class_dirs if d.name in allowed_set]
        print(f"schema restricts calibration to {len(allowed_set)} parts_with_models")
    if args.classes:
        wanted = set(args.classes.split(","))
        class_dirs = [d for d in class_dirs if d.name in wanted]
    if not class_dirs:
        sys.exit("No matching part folders to calibrate")

    results: list[PartResult] = []
    for class_dir in class_dirs:
        part = class_dir.name
        print(f"=== {part} ===")
        model_path = find_model_path(class_dir)
        if model_path is None:
            results.append(PartResult(part=part, status="SKIPPED (no model.pt found)"))
            print("  SKIPPED (no model.pt found)\n")
            continue

        normal_dir = args.normal_root.expanduser().resolve() / part
        anomaly_dir = (args.anomaly_root.expanduser().resolve() / part) if args.anomaly_root else None
        try:
            res = calibrate_part(part, model_path, normal_dir, anomaly_dir, args)
        except Exception as e:  # one bad part must not kill the whole run
            res = PartResult(part=part, status=f"FAILED: {type(e).__name__}: {e}")
        results.append(res)

        print(f"  status: {res.status}")
        if res.threshold is not None:
            print(f"  policy={res.policy_used} threshold={res.threshold:.4f} "
                  f"auroc={res.auroc if res.auroc is None else round(res.auroc, 3)} "
                  f"recall={res.metrics.get('recall')}")
        for w in res.warnings:
            print(f"  WARN: {w}")
        print()

    write_outputs(results, args)

    print("\n=== Summary ===")
    for r in results:
        thr = "—" if r.threshold is None else f"{r.threshold:.4f}"
        print(f"  {r.part:<24} {r.status.split()[0]:<8} thr={thr}")


if __name__ == "__main__":
    main()
