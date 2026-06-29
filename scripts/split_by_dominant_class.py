#!/usr/bin/env python3
"""
Split images into per-class folders based on each image's DOMINANT
(largest total annotated area) hazard class, using a COCO-format
annotations JSON.

Each image goes into exactly ONE folder: the class with the largest
summed annotation area in that image. Images with no annotations at
all go into a 'no_hazard' folder.

Usage:
    python split_by_dominant_class.py /path/to/coco_annotations.json /path/to/output_dir [--images-dir /path/to/images] [--move]

By default images are COPIED (originals untouched). Pass --move to
move them instead.
"""
import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path


def load_coco(coco_path: Path):
    with coco_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_category_lookup(categories):
    """Dedupe categories by id, keep first name seen per id (same logic as extract_classes.py)."""
    by_id = {}
    for c in categories:
        by_id.setdefault(c["id"], c["name"])
    return by_id


def annotation_area(ann: dict) -> float:
    """Prefer the COCO 'area' field; fall back to bbox area if missing/zero."""
    area = ann.get("area")
    if area:
        return float(area)
    bbox = ann.get("bbox")
    if bbox and len(bbox) == 4:
        return float(bbox[2]) * float(bbox[3])
    return 0.0


def find_image_path(file_name: str, images_dir: Path):
    candidate = images_dir / file_name
    if candidate.exists():
        return candidate
    # fall back: search by basename anywhere under images_dir (handles
    # COCO file_name paths that don't match the actual folder layout)
    matches = list(images_dir.rglob(Path(file_name).name))
    return matches[0] if matches else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coco_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--images-dir", type=Path, default=None,
                         help="Directory containing the actual image files. "
                              "Defaults to the COCO json's parent directory.")
    parser.add_argument("--move", action="store_true", help="Move files instead of copying.")
    args = parser.parse_args()

    coco_path = args.coco_json.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    images_dir = (args.images_dir or coco_path.parent).expanduser().resolve()

    if not coco_path.exists():
        sys.exit(f"File not found: {coco_path}")

    data = load_coco(coco_path)
    cat_lookup = build_category_lookup(data.get("categories", []))
    if not cat_lookup:
        sys.exit("No 'categories' found in COCO json.")

    images = {img["id"]: img for img in data.get("images", [])}
    if not images:
        sys.exit("No 'images' found in COCO json.")

    # sum area per category, per image
    area_by_image_cat = defaultdict(lambda: defaultdict(float))
    for ann in data.get("annotations", []):
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        area_by_image_cat[img_id][cat_id] += annotation_area(ann)

    output_dir.mkdir(parents=True, exist_ok=True)

    stats = defaultdict(int)
    missing = []
    transfer = shutil.move if args.move else shutil.copy2

    for img_id, img_info in images.items():
        file_name = img_info["file_name"]
        src_path = find_image_path(file_name, images_dir)

        if src_path is None:
            missing.append(file_name)
            continue

        cat_areas = area_by_image_cat.get(img_id)
        if not cat_areas:
            class_name = "no_hazard"
        else:
            dominant_cat_id = max(cat_areas, key=cat_areas.get)
            class_name = cat_lookup.get(dominant_cat_id, f"unknown_id_{dominant_cat_id}")

        dest_dir = output_dir / class_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / src_path.name

        transfer(str(src_path), str(dest_path))
        stats[class_name] += 1

    action = "Moved" if args.move else "Copied"
    print(f"{action} {sum(stats.values())} images into {len(stats)} folders under {output_dir}\n")
    for class_name in sorted(stats, key=lambda c: -stats[c]):
        print(f"  {class_name}: {stats[class_name]}")

    if missing:
        print(f"\nWARNING: {len(missing)} image file(s) referenced in the JSON were not found "
              f"under {images_dir} (use --images-dir to point at the right folder):")
        for fn in missing[:20]:
            print(f"  {fn}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more")


if __name__ == "__main__":
    main()
