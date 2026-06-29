"""
TRACK 3 — Train the unified segmentation model (parts + items + hazards).

One YOLOv8-seg model with ALL classes from schema.yaml. Presence/absence and
zone logic are inference-time rules on top (src/pipeline) — DRY: one model,
one training pipeline, no duplicated per-item detectors.

Usage:
  # 1) convert synthetic COCO -> YOLO layout
  python src/train/train_seg.py convert --coco data/synthetic/run01/coco_annotations.json --name synth01
  # 2) train on synthetic
  python src/train/train_seg.py train --dataset synth01 --epochs 80
  # 3) fine-tune on corrected real labels (sim-to-real closing)
  python src/train/train_seg.py convert --coco data/real/labeled/corrected_coco.json --name real01
  python src/train/train_seg.py train --dataset real01 --weights models/seg_synth/weights/best.pt --epochs 30 --lr 1e-4
  # 4) evaluate any weights on any dataset (this is your sim-to-real table)
  python src/train/train_seg.py eval --dataset real01 --weights models/seg_synth/weights/best.pt
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from pycocotools import mask as mask_utils

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from utils.common import load_coco, load_schema, split_coco  # noqa: E402

DATASETS_DIR = REPO / "data/yolo"


# ------------------------------------------------------------- conversion
def seg_to_polygons(ann: dict, w: int, h: int) -> list[list[float]]:
    """COCO segmentation (RLE or polygon) -> normalized YOLO polygons."""
    import cv2
    seg = ann["segmentation"]
    if isinstance(seg, list):                       # already polygons
        polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in seg]
    else:                                           # RLE -> contours
        counts = seg["counts"]
        if isinstance(counts, list):                # uncompressed RLE -> compress
            rle = mask_utils.frPyObjects(seg, seg["size"][0], seg["size"][1])
        elif isinstance(counts, str):
            rle = {"counts": counts.encode(), "size": seg["size"]}
        else:
            rle = {"counts": counts, "size": seg["size"]}
        m = mask_utils.decode(rle)
        if m.ndim == 3:
            m = m[:, :, 0]
        m = m.astype("uint8")
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = [c.reshape(-1, 2).astype(np.float64) for c in contours if len(c) >= 3]
    out = []
    for p in polys:
        p[:, 0] /= w
        p[:, 1] /= h
        out.append(p.flatten().tolist())
    return out


def convert(coco_path: Path, name: str, val_frac: float) -> Path:
    schema = load_schema()
    coco = load_coco(coco_path)
    root = DATASETS_DIR / name
    train, val = split_coco(coco, val_frac=val_frac)
    for split_name, split in (("train", train), ("val", val)):
        img_dir = root / "images" / split_name
        lbl_dir = root / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        anns_by_img = {}
        for a in split["annotations"]:
            anns_by_img.setdefault(a["image_id"], []).append(a)
        for im in split["images"]:
            src = (coco_path.parent / im["file_name"])
            if not src.exists():
                src = REPO / im["file_name"]
            dst = img_dir / f"{im['id']:08d}{src.suffix}"
            shutil.copy(src, dst)
            lines = []
            for a in anns_by_img.get(im["id"], []):
                for poly in seg_to_polygons(a, im["width"], im["height"]):
                    if len(poly) >= 6:
                        coords = " ".join(f"{v:.5f}" for v in poly)
                        lines.append(f"{a['category_id']} {coords}")
            (lbl_dir / f"{im['id']:08d}.txt").write_text("\n".join(lines))
    data_yaml = {
        "path": str(root), "train": "images/train", "val": "images/val",
        "names": {i: n for i, n in enumerate(schema.all_class_names)},
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data_yaml))
    print(f"YOLO dataset -> {root}")
    return root


# ------------------------------------------------------------- train/eval
def train(dataset: str, weights: str, epochs: int, lr: float, imgsz: int, run: str, workers: int):
    from ultralytics import YOLO
    model = YOLO(weights)
    model.train(
        data=str(DATASETS_DIR / dataset / "data.yaml"),
        epochs=epochs, imgsz=imgsz, lr0=lr,
        project=str(REPO / "models"), name=run,
        # synthetic data is clean — these augs matter for sim-to-real:
        hsv_h=0.03, hsv_s=0.6, hsv_v=0.5, degrees=8, translate=0.1,
        scale=0.4, fliplr=0.0,   # NO horizontal flip: left/right classes!
        mosaic=0.8, close_mosaic=10, workers=workers,
    )


def evaluate(dataset: str, weights: str):
    from ultralytics import YOLO
    model = YOLO(weights)
    metrics = model.val(data=str(DATASETS_DIR / dataset / "data.yaml"), split="val")
    print(f"mAP50(box)={metrics.box.map50:.3f}  mAP50(mask)={metrics.seg.map50:.3f}")
    print("Per-class mAP50(mask):")
    schema = load_schema()
    for i, ap in enumerate(metrics.seg.ap50):
        print(f"  {schema.all_class_names[metrics.seg.ap_class_index[i]]:>24s}: {ap:.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--coco", type=Path, required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--val_frac", type=float, default=0.15)
    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True)
    t.add_argument("--weights", default="yolov8s-seg.pt")
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--imgsz", type=int, default=960)
    t.add_argument("--run", default="seg")
    t.add_argument("--workers", type=int, default=4)
    e = sub.add_parser("eval")
    e.add_argument("--dataset", required=True)
    e.add_argument("--weights", required=True)
    a = ap.parse_args()

    if a.cmd == "convert":
        convert(a.coco, a.name, a.val_frac)
    elif a.cmd == "train":
        train(a.dataset, a.weights, a.epochs, a.lr, a.imgsz, a.run, a.workers)
    else:
        evaluate(a.dataset, a.weights)


if __name__ == "__main__":
    main()
