"""
TRACK 6 — End-to-end inspection: video in -> findings JSON + report out.

python src/pipeline/run_inspection.py --video my_walkaround.mp4 \
    --weights models/seg_real/weights/best.pt --report

Pipeline per sampled frame:
  1. YOLOv8-seg -> visible parts (+areas), detected items, detected hazards
  2. CoverageTracker.update()
  3. AnomalyScorer on part crops (every Nth frame to stay fast)
Then checklist evaluation (schema-driven) and optional VLM report.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from anomaly.anomaly import AnomalyScorer  # noqa: E402
from coverage.tracker import CoverageTracker, FrameObservation  # noqa: E402
from utils.common import load_schema  # noqa: E402

SAMPLE_FPS = 3          # analyze 3 frames/sec
ANOMALY_EVERY = 5       # run anomaly scoring on every 5th analyzed frame
ITEM_CONF = 0.45        # min confidence to call an item "present"
ITEM_MIN_HITS = 3       # frames an item must appear in (kills 1-frame ghosts)


def iter_frames(source: Path):
    """Yield (t_seconds, frame) from a video file OR a folder of images.
    Image folders are treated as 1 frame/sec in filename-sorted order, so the
    same temporal smoothing applies (window sizes assume SAMPLE_FPS anyway)."""
    if source.is_dir():
        imgs = sorted(list(source.rglob("*.jpg")) + list(source.rglob("*.png")))
        if not imgs:
            raise SystemExit(f"No .jpg/.png images found under {source}")
        for i, p in enumerate(imgs):
            frame = cv2.imread(str(p))
            if frame is not None:
                yield float(i), frame
        return
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / SAMPLE_FPS))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            yield idx / fps, frame
        idx += 1
    cap.release()


def analyze_video(source: Path, weights: str, schema) -> dict:
    """`source` may be a video file or a directory of images."""
    from ultralytics import YOLO
    model = YOLO(weights)
    names = model.names
    part_set, item_set, hazard_set = (
        set(schema.part_names), set(schema.item_names), set(schema.hazard_names))

    tracker = CoverageTracker(schema)
    scorer = AnomalyScorer()
    item_hits: dict[str, int] = defaultdict(int)
    hazard_hits: dict[str, int] = defaultdict(int)
    anomaly_scores: dict[str, list[float]] = defaultdict(list)

    analyzed = 0
    for t, frame in iter_frames(source):
        h, w = frame.shape[:2]
        res = model(frame, conf=0.35, verbose=False)[0]
        part_areas: dict[str, float] = defaultdict(float)
        if res.boxes is not None:
            for box, cls, conf in zip(res.boxes.xyxy.cpu().numpy(),
                                      res.boxes.cls.cpu().numpy().astype(int),
                                      res.boxes.conf.cpu().numpy()):
                name = names[cls]
                x0, y0, x1, y1 = box
                area_frac = ((x1 - x0) * (y1 - y0)) / (w * h)
                if name in part_set:
                    part_areas[name] = max(part_areas[name], area_frac)
                    if (analyzed % ANOMALY_EVERY == 0
                            and name in schema.anomaly_cfg["parts_with_models"]
                            and area_frac > 0.03):
                        crop = frame[int(y0):int(y1), int(x0):int(x1)]
                        s, _ = scorer.score(name, crop)
                        if s >= 0:
                            anomaly_scores[name].append(s)
                elif name in item_set and conf >= ITEM_CONF:
                    item_hits[name] += 1
                elif name in hazard_set and conf >= ITEM_CONF:
                    hazard_hits[name] += 1
        tracker.update(FrameObservation(t=t, part_areas=dict(part_areas)))
        analyzed += 1

    default_thr = schema.anomaly_cfg["score_threshold"]
    per_part_thr = load_part_thresholds()
    return {
        "source": str(source),
        "frames_analyzed": analyzed,
        "coverage": tracker.summary(),
        "items_detected": {k: v for k, v in item_hits.items() if v >= ITEM_MIN_HITS},
        "hazards_detected": {k: v for k, v in hazard_hits.items() if v >= ITEM_MIN_HITS},
        "anomalies": {
            part: {"max_score": round(max(s), 3), "n_checks": len(s),
                   "threshold": per_part_thr.get(part, default_thr),
                   "flagged": max(s) >= per_part_thr.get(part, default_thr)}
            for part, s in anomaly_scores.items() if s
        },
    }


def evaluate_checklist(findings: dict, schema) -> list[dict]:
    """Schema-driven: each checklist item resolved from findings. No hardcoding."""
    covered = set(findings["coverage"]["zones_covered"])
    items = findings["items_detected"]
    hazards = findings["hazards_detected"]
    anomalies = findings["anomalies"]
    results = []
    for chk in schema.checklist:
        zone_seen = chk["zone"] in covered
        if not zone_seen:
            status, detail = "NOT_INSPECTED", f"zone '{chk['zone']}' never covered"
        elif chk["method"] == "item_absent":
            present = chk["item"] in items
            status = "FAIL" if present else "PASS"
            detail = (f"{chk['item']} detected in {items[chk['item']]} frames"
                      if present else f"{chk['item']} not detected")
        elif chk["method"] == "hazard_absent":
            present = chk["hazard"] in hazards
            status = "FAIL" if present else "PASS"
            detail = (f"{chk['hazard']} detected" if present
                      else f"no {chk['hazard']} detected")
        elif chk["method"] == "anomaly":
            zone_parts = next(z["parts"] for z in schema.zones
                              if z["name"] == chk["zone"])
            flagged = [p for p in zone_parts
                       if anomalies.get(p, {}).get("flagged")]
            checked = [p for p in zone_parts if p in anomalies]
            if flagged:
                status, detail = "FAIL", f"anomaly flagged on: {', '.join(flagged)}"
            elif checked:
                status, detail = "PASS", f"checked: {', '.join(checked)}"
            else:
                status, detail = "NOT_INSPECTED", "no anomaly checks ran for zone parts"
        else:
            status, detail = "NOT_INSPECTED", f"unknown method {chk['method']}"
        results.append({"id": chk["id"], "zone": chk["zone"], "text": chk["text"],
                        "status": status, "detail": detail})
    return results


def load_part_thresholds() -> dict[str, float]:
    """Per-part thresholds written by src/eval/calibrate_anomaly.py (optional)."""
    import yaml
    p = REPO / "models/anomaly/thresholds.yaml"
    if p.exists():
        return yaml.safe_load(p.read_text()) or {}
    return {}


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="walkaround video file")
    src.add_argument("--images", type=Path, help="folder of walkaround images")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, default=REPO / "outputs")
    ap.add_argument("--report", action="store_true",
                    help="also generate the VLM markdown report")
    args = ap.parse_args()
    source = args.video or args.images

    schema = load_schema()
    findings = analyze_video(source, args.weights, schema)
    findings["checklist"] = evaluate_checklist(findings, schema)

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / f"{source.stem}_findings.json"
    out_json.write_text(json.dumps(findings, indent=2))
    print(f"Findings -> {out_json}")

    n = lambda s: sum(1 for c in findings["checklist"] if c["status"] == s)  # noqa: E731
    print(f"Checklist: {n('PASS')} PASS / {n('FAIL')} FAIL / "
          f"{n('NOT_INSPECTED')} NOT_INSPECTED "
          f"| coverage {findings['coverage']['coverage_pct']}%")

    if args.report:
        from report.generate_report import generate
        md = generate(findings)
        out_md = args.out / f"{source.stem}_report.md"
        out_md.write_text(md)
        print(f"Report -> {out_md}")


if __name__ == "__main__":
    main()
