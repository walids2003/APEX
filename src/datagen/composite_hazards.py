"""
TRACK 1b — Composite hazards (fluid_puddle, ice_frost, fod_debris) onto real
clean frames. You cannot stage a fuel leak or wing ice at an airport — so we
manufacture the positives, with auto-generated COCO labels, and merge them
into training data.

PREP (team job, ~half a day):
  assets/hazard_cutouts/fluid_puddle/*.png   20-40 transparent-bg puddle photos
  assets/hazard_cutouts/ice_frost/*.png      frost/ice texture cutouts (whiteish)
  assets/hazard_cutouts/fod_debris/*.png     rags, caps, tools, stones cutouts
  Sources: your own photos (oil puddle in a parking lot, freezer frost) or
  CC0 images; cut out backgrounds with GIMP/remove.bg. Save as RGBA PNG.

RUN:
  python src/datagen/composite_hazards.py --frames data/real/frames \
      --out data/composited --per_image 1 --p_hazard 0.4 \
      [--weights models/seg_synth/weights/best.pt]

Placement rules (simple by design):
  fluid_puddle -> bottom band of the image (the ground), perspective-squashed
  fod_debris   -> bottom band, small scale
  ice_frost    -> ONLY if --weights given: alpha-blended INSIDE a detected
                  wing/stabilizer mask. Without weights, ice is skipped
                  (pasting frost on sky looks absurd and teaches the model junk).
Output: images + coco_annotations.json (merge with your other training COCO
via train_seg.py convert on each, or just convert this one as its own dataset).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from utils.common import empty_coco, load_schema, save_coco  # noqa: E402

CUTOUT_DIR = REPO / "assets/hazard_cutouts"
GROUND_HAZARDS = ("fluid_puddle", "fod_debris")
SURFACE_HAZARDS = ("ice_frost",)
ICE_TARGET_PARTS = {"wing_left", "wing_right", "horizontal_stabilizer", "fuselage"}


def load_cutouts() -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {}
    for cls_dir in CUTOUT_DIR.iterdir() if CUTOUT_DIR.exists() else []:
        imgs = []
        for p in sorted(cls_dir.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                imgs.append(img)
        if imgs:
            out[cls_dir.name] = imgs
    return out


def paste_rgba(frame: np.ndarray, cutout: np.ndarray, x: int, y: int,
               alpha_scale: float = 1.0) -> tuple[int, int, int, int] | None:
    """Alpha-blend cutout onto frame at (x, y) top-left. Returns bbox xywh."""
    h, w = frame.shape[:2]
    ch, cw = cutout.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + cw), min(h, y + ch)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    cut = cutout[y0 - y : y1 - y, x0 - x : x1 - x]
    alpha = (cut[:, :, 3:4].astype(np.float32) / 255.0) * alpha_scale
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (alpha * cut[:, :, :3] + (1 - alpha) * region).astype(np.uint8)
    return (x0, y0, x1 - x0, y1 - y0)


def place_ground_hazard(frame: np.ndarray, cutout: np.ndarray, cls: str,
                        rng: random.Random) -> tuple[int, int, int, int] | None:
    h, w = frame.shape[:2]
    scale_range = (0.10, 0.30) if cls == "fluid_puddle" else (0.03, 0.10)
    target_w = int(w * rng.uniform(*scale_range))
    s = target_w / cutout.shape[1]
    # perspective squash for puddles lying on the ground
    sy = s * (rng.uniform(0.25, 0.5) if cls == "fluid_puddle" else rng.uniform(0.7, 1.0))
    cut = cv2.resize(cutout, None, fx=s, fy=sy, interpolation=cv2.INTER_AREA)
    x = rng.randint(0, max(1, w - cut.shape[1]))
    y = rng.randint(int(h * 0.70), max(int(h * 0.70) + 1, h - cut.shape[0]))
    return paste_rgba(frame, cut, x, y, alpha_scale=rng.uniform(0.8, 1.0))


def place_ice(frame: np.ndarray, cutout: np.ndarray, mask: np.ndarray,
              rng: random.Random) -> tuple[int, int, int, int] | None:
    """Blend a frost texture inside a part mask region, low alpha (frost is thin)."""
    ys, xs = np.where(mask > 0)
    if len(xs) < 500:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pw = max(32, int((x1 - x0) * rng.uniform(0.3, 0.8)))
    ph = max(32, int((y1 - y0) * rng.uniform(0.3, 0.8)))
    cut = cv2.resize(cutout, (pw, ph), interpolation=cv2.INTER_AREA)
    px = rng.randint(x0, max(x0 + 1, x1 - pw))
    py = rng.randint(y0, max(y0 + 1, y1 - ph))
    # clip cutout alpha to the part mask so frost never bleeds onto background
    sub = mask[py:py + cut.shape[0], px:px + cut.shape[1]]
    cut = cut.copy()
    cut[:, :, 3] = (cut[:sub.shape[0], :sub.shape[1], 3]
                    * (sub[:cut.shape[0], :cut.shape[1]] > 0)).astype(np.uint8)
    return paste_rgba(frame, cut, px, py, alpha_scale=rng.uniform(0.45, 0.75))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=REPO / "data/real/frames")
    ap.add_argument("--out", type=Path, default=REPO / "data/composited")
    ap.add_argument("--weights", default=None,
                    help="seg weights; enables ice_frost placement on wings")
    ap.add_argument("--per_image", type=int, default=1)
    ap.add_argument("--p_hazard", type=float, default=0.4,
                    help="probability a frame gets hazards at all (keep negatives!)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    schema = load_schema()
    rng = random.Random(args.seed)
    cutouts = load_cutouts()
    if not cutouts:
        raise SystemExit(f"No RGBA cutouts found in {CUTOUT_DIR} — see docstring PREP.")
    print(f"Cutouts: { {k: len(v) for k, v in cutouts.items()} }")

    seg_model = None
    if args.weights and "ice_frost" in cutouts:
        from ultralytics import YOLO
        seg_model = YOLO(args.weights)

    img_out = args.out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    coco = empty_coco(schema)
    ann_id = img_id = 0

    for fp in sorted(args.frames.rglob("*.jpg")):
        frame = cv2.imread(str(fp))
        if frame is None:
            continue
        anns: list[dict] = []
        if rng.random() < args.p_hazard:
            for _ in range(args.per_image):
                avail = [c for c in cutouts
                         if c in GROUND_HAZARDS or (c in SURFACE_HAZARDS and seg_model)]
                if not avail:
                    break
                cls = rng.choice(avail)
                cut = rng.choice(cutouts[cls])
                if cls in GROUND_HAZARDS:
                    bbox = place_ground_hazard(frame, cut, cls, rng)
                else:
                    res = seg_model(frame, conf=0.5, verbose=False)[0]
                    bbox = None
                    if res.masks is not None:
                        cands = [m for m, c in zip(res.masks.data.cpu().numpy(),
                                                   res.boxes.cls.cpu().numpy().astype(int))
                                 if seg_model.names[c] in ICE_TARGET_PARTS]
                        if cands:
                            m = cv2.resize(rng.choice(cands).astype(np.uint8),
                                           (frame.shape[1], frame.shape[0]))
                            bbox = place_ice(frame, cut, m, rng)
                if bbox:
                    anns.append({"id": ann_id, "image_id": img_id,
                                 "category_id": schema.class_id(cls),
                                 "bbox": [float(v) for v in bbox],
                                 "segmentation": [[bbox[0], bbox[1],
                                                   bbox[0] + bbox[2], bbox[1],
                                                   bbox[0] + bbox[2], bbox[1] + bbox[3],
                                                   bbox[0], bbox[1] + bbox[3]]],
                                 "area": float(bbox[2] * bbox[3]), "iscrowd": 0})
                    ann_id += 1
        out_name = f"comp_{img_id:07d}.jpg"
        cv2.imwrite(str(img_out / out_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        coco["images"].append({"id": img_id, "file_name": f"images/{out_name}",
                               "width": frame.shape[1], "height": frame.shape[0]})
        img_id += 1

    save_coco(coco, args.out / "coco_annotations.json")
    n_haz = sum(1 for a in coco["annotations"])
    print(f"{img_id} images ({n_haz} hazard instances) -> {args.out}")
    print("Next: python src/train/train_seg.py convert --coco "
          f"{args.out / 'coco_annotations.json'} --name composited01")


if __name__ == "__main__":
    main()
