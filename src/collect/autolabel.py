"""
TRACK 2b — Auto-label real frames with GroundingDINO (open-vocab boxes)
            + SAM (masks), export COCO for human correction in CVAT/Label Studio.

python src/collect/autolabel.py --frames data/real/frames --out data/real/labeled/auto_coco.json

Workflow: this gets you ~80% of the way; humans CORRECT, not label from scratch.
Import auto_coco.json into CVAT ("Upload annotations" -> COCO 1.0), fix, re-export.
The corrected file becomes your REAL validation/finetune set. Never train on
uncorrected auto-labels — silent label noise will poison your sim-to-real eval.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                          SamModel, SamProcessor)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from utils.common import empty_coco, load_schema, save_coco  # noqa: E402

# Natural-language prompts per class — GroundingDINO matches text, so phrase
# them like a human would. Tune these on 20 images before a full run.
PROMPTS = {
    "propeller": "airplane propeller",
    "spinner": "propeller spinner cone",
    "cowling": "airplane engine cowling",
    "nose_gear": "airplane nose landing gear wheel",
    "main_gear_left": "airplane main landing gear wheel",
    "main_gear_right": "airplane main landing gear wheel",
    "wing_left": "airplane wing",
    "wing_right": "airplane wing",
    "aileron_left": "aileron control surface on wing",
    "aileron_right": "aileron control surface on wing",
    "flap_left": "wing flap",
    "flap_right": "wing flap",
    "wing_strut_left": "wing support strut",
    "wing_strut_right": "wing support strut",
    "pitot_tube": "pitot tube under airplane wing",
    "fuselage": "airplane fuselage body",
    "windshield": "airplane windshield",
    "horizontal_stabilizer": "horizontal tail stabilizer",
    "elevator": "elevator tail control surface",
    "vertical_stabilizer": "vertical tail fin",
    "rudder": "rudder tail control surface",
    "pitot_cover": "red pitot tube cover",
    "chocks": "yellow wheel chocks",
    "tow_bar": "aircraft tow bar",
    "tiedown_rope": "tie down rope on airplane",
    "rbf_streamer": "red remove before flight ribbon flag",
    "cowl_plug": "red engine cowl plug",
    "fluid_puddle": "fluid puddle on ground",
    "ice_frost": "ice frost on airplane surface",
    "fod_debris": "debris on the ground",
}

BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.30

# NOTE: GroundingDINO can't tell left from right — it labels "wing". We collapse
# L/R pairs to the left class at auto-label time; humans fix sides in CVAT.
SIDE_COLLAPSE = {
    "main_gear_right": "main_gear_left", "wing_right": "wing_left",
    "aileron_right": "aileron_left", "flap_right": "flap_left",
    "wing_strut_right": "wing_strut_left",
}


def load_models(device: str):
    gd_id = "IDEA-Research/grounding-dino-base"
    sam_id = "facebook/sam-vit-base"
    gd_proc = AutoProcessor.from_pretrained(gd_id)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device).eval()
    sam_proc = SamProcessor.from_pretrained(sam_id)
    sam = SamModel.from_pretrained(sam_id).to(device).eval()
    return gd_proc, gd, sam_proc, sam


@torch.no_grad()
def label_image(img: Image.Image, models, schema, device: str) -> list[dict]:
    gd_proc, gd, sam_proc, sam = models
    # one query string per unique prompt (deduped after side collapse)
    classes = [c for c in schema.all_class_names if c not in SIDE_COLLAPSE]
    text = ". ".join(PROMPTS[c] for c in classes) + "."
    inputs = gd_proc(images=img, text=text, return_tensors="pt").to(device)
    out = gd(**inputs)
    results = gd_proc.post_process_grounded_object_detection(
        out, inputs.input_ids, box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD, target_sizes=[img.size[::-1]])[0]

    prompt_to_class = {PROMPTS[c]: c for c in classes}
    anns = []
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        cls = prompt_to_class.get(label)
        if cls is None:
            # GD returns matched sub-phrases; fall back to substring match
            cands = [c for p, c in prompt_to_class.items() if label in p or p in label]
            if not cands:
                continue
            cls = cands[0]
        box_xyxy = box.tolist()
        # SAM mask from the box prompt
        sam_inputs = sam_proc(img, input_boxes=[[box_xyxy]], return_tensors="pt").to(device)
        sam_out = sam(**sam_inputs)
        masks = sam_proc.image_processor.post_process_masks(
            sam_out.pred_masks.cpu(), sam_inputs["original_sizes"].cpu(),
            sam_inputs["reshaped_input_sizes"].cpu())[0]
        best = masks[0][sam_out.iou_scores[0, 0].argmax().item()].numpy().astype(np.uint8)
        rle = mask_utils.encode(np.asfortranarray(best))
        rle["counts"] = rle["counts"].decode("utf-8")
        x0, y0, x1, y1 = box_xyxy
        anns.append({
            "category_id": schema.class_id(cls),
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "segmentation": rle,
            "score": float(score),
            "area": float(mask_utils.area(
                {"counts": rle["counts"].encode(), "size": rle["size"]})),
            "iscrowd": 0,
        })
    return anns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=REPO / "data/real/frames")
    ap.add_argument("--out", type=Path, default=REPO / "data/real/labeled/auto_coco.json")
    ap.add_argument("--limit", type=int, default=0, help="0 = all frames")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    schema = load_schema()
    models = load_models(device)
    coco = empty_coco(schema)

    frames = sorted(args.frames.rglob("*.jpg"))
    if args.limit:
        frames = frames[: args.limit]
    print(f"Auto-labeling {len(frames)} frames on {device}")

    ann_id = 0
    for img_id, fp in enumerate(frames):
        img = Image.open(fp).convert("RGB")
        coco["images"].append({"id": img_id, "file_name": str(fp.relative_to(REPO)),
                               "width": img.width, "height": img.height})
        for ann in label_image(img, models, schema, device):
            ann.update({"id": ann_id, "image_id": img_id})
            coco["annotations"].append(ann)
            ann_id += 1
        if img_id % 25 == 0:
            print(f"  {img_id}/{len(frames)} ({ann_id} annotations)")

    save_coco(coco, args.out)
    print(f"Wrote {ann_id} annotations -> {args.out}\nNext: import into CVAT and CORRECT.")


if __name__ == "__main__":
    main()
