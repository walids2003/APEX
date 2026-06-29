"""
TRACK 4 — Per-part unsupervised anomaly detection (PatchCore via anomalib).

Why: you cannot enumerate every dent/crack/oil-streak. So train ONLY on
healthy part crops (cheap to get!) and flag deviations with a heatmap.

Step 1: crop part patches from images using the seg model
  python src/anomaly/anomaly.py extract --images data/real/frames --weights models/seg_real/weights/best.pt
Step 2: manually SORT data/patches/<part>/ -> keep only HEALTHY crops in 'good/'
        move anything damaged/weird to 'defect/' (used for testing only)
Step 3: train one PatchCore per part
  python src/anomaly/anomaly.py train
Step 4: score a single crop (used by the pipeline)
  python src/anomaly/anomaly.py infer --part wing_left --image some_crop.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from utils.common import load_schema  # noqa: E402

PATCH_DIR = REPO / "data/patches"
MODEL_DIR = REPO / "models/anomaly"


# ------------------------------------------------------------- extraction
def extract(images_dir: Path, weights: str, conf: float = 0.5):
    from ultralytics import YOLO
    schema = load_schema()
    wanted = set(schema.anomaly_cfg["parts_with_models"])
    size = schema.anomaly_cfg["patch_size"]
    model = YOLO(weights)
    names = model.names

    count = 0
    for img_path in sorted(images_dir.rglob("*.jpg")):
        res = model(str(img_path), conf=conf, verbose=False)[0]
        if res.masks is None:
            continue
        img = cv2.imread(str(img_path))
        for box, cls in zip(res.boxes.xyxy.cpu().numpy(),
                            res.boxes.cls.cpu().numpy().astype(int)):
            part = names[cls]
            if part not in wanted:
                continue
            x0, y0, x1, y1 = box.astype(int)
            if (x1 - x0) < 64 or (y1 - y0) < 64:   # too small to judge
                continue
            crop = cv2.resize(img[y0:y1, x0:x1], (size, size))
            out = PATCH_DIR / part / "unsorted"
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{img_path.stem}_{count:06d}.jpg"), crop)
            count += 1
    print(f"Extracted {count} patches -> {PATCH_DIR}/<part>/unsorted/")
    print("NOW: manually sort each part's 'unsorted/' into 'good/' and 'defect/'.")
    print("Team job: ~1-2 hours per person for a few thousand patches. Do it properly —")
    print("a single damaged patch inside good/ poisons that part's memory bank.")


# ------------------------------------------------------------- training
def train():
    """One PatchCore model per part that has a good/ folder."""
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    schema = load_schema()
    for part in schema.anomaly_cfg["parts_with_models"]:
        good = PATCH_DIR / part / "good"
        if not good.exists() or len(list(good.glob("*.jpg"))) < 30:
            print(f"[skip] {part}: need >=30 healthy patches in {good}")
            continue
        defect = PATCH_DIR / part / "defect"
        datamodule = Folder(
            name=part,
            root=str(PATCH_DIR / part),
            normal_dir="good",
            abnormal_dir="defect" if defect.exists() and any(defect.iterdir()) else None,
        )
        model = Patchcore()  # WideResNet50 backbone, coreset sampling — defaults are solid
        engine = Engine(default_root_dir=str(MODEL_DIR / part))
        engine.fit(model=model, datamodule=datamodule)
        if datamodule.abnormal_dir:
            engine.test(model=model, datamodule=datamodule)
        print(f"[done] {part} -> {MODEL_DIR / part}")


# ------------------------------------------------------------- inference
class AnomalyScorer:
    """Loads per-part PatchCore checkpoints once; scores BGR crops."""

    def __init__(self):
        self.engines = {}

    def _load(self, part: str):
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        ckpts = sorted((MODEL_DIR / part).rglob("*.ckpt"))
        if not ckpts:
            return None
        model = Patchcore.load_from_checkpoint(str(ckpts[-1]))
        self.engines[part] = (Engine(), model)
        return self.engines[part]

    def score(self, part: str, crop_bgr: np.ndarray) -> tuple[float, np.ndarray | None]:
        """Returns (anomaly_score in [0,1] approx, heatmap or None)."""
        import tempfile

        from anomalib.data import PredictDataset
        entry = self.engines.get(part) or self._load(part)
        if entry is None:
            return -1.0, None                       # no model for this part
        engine, model = entry
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "crop.png"
            cv2.imwrite(str(p), crop_bgr)
            preds = engine.predict(model=model, dataset=PredictDataset(path=p))
        pred = preds[0]
        score = float(pred.pred_score) if hasattr(pred, "pred_score") else float(pred["pred_scores"])
        amap = getattr(pred, "anomaly_map", None)
        heat = amap.squeeze().cpu().numpy() if amap is not None else None
        return score, heat


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--images", type=Path, required=True)
    e.add_argument("--weights", required=True)
    sub.add_parser("train")
    i = sub.add_parser("infer")
    i.add_argument("--part", required=True)
    i.add_argument("--image", type=Path, required=True)
    a = ap.parse_args()

    if a.cmd == "extract":
        extract(a.images, a.weights)
    elif a.cmd == "train":
        train()
    else:
        scorer = AnomalyScorer()
        score, _ = scorer.score(a.part, cv2.imread(str(a.image)))
        print(f"{a.part}: anomaly score = {score:.3f}")


if __name__ == "__main__":
    main()
