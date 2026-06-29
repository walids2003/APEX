#!/usr/bin/env python3
"""
Crop every individual annotation instance out of its image using its
COCO segmentation polygon, and save each crop into a folder named
after that annotation's class. One annotation -> one cropped file.

Result: <output_dir>/<class_name>/<source_stem>_ann<ann_id>.png
(one folder per unique category id -> 25 folders for your dataset)

Usage:
    python crop_by_seg_mask.py /path/to/coco_annotations.json /path/to/output_dir \
        [--images-dir /path/to/images] [--background transparent|black|white] [--padding 0]

Background modes (what happens to pixels OUTSIDE the polygon, inside the crop box):
    transparent (default) -> RGBA, alpha=0 outside the mask
    black                 -> RGB, filled black outside the mask
    white                 -> RGB, filled white outside the mask
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_coco(coco_path: Path):
    with coco_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_category_lookup(categories):
    """Dedupe categories by id, keep first name seen per id."""
    by_id = {}
    for c in categories:
        by_id.setdefault(c["id"], c["name"])
    return by_id


def find_image_path(file_name: str, images_dir: Path):
    candidate = images_dir / file_name
    if candidate.exists():
        return candidate
    matches = list(images_dir.rglob(Path(file_name).name))
    return matches[0] if matches else None


def polygon_mask(segmentation, width: int, height: int) -> Image.Image:
    """Build a single-channel (L) PIL mask image from a COCO polygon segmentation list."""
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for poly in segmentation:
        if len(poly) < 6:
            continue  # need at least 3 points
        points = list(zip(poly[0::2], poly[1::2]))
        draw.polygon(points, fill=255)
    return mask


def decode_uncompressed_rle(counts, height: int, width: int) -> np.ndarray:
    """Decode COCO 'uncompressed' RLE (counts = list of run lengths, column-major)."""
    flat = np.zeros(height * width, dtype=np.uint8)
    pos = 0
    val = 0
    for c in counts:
        flat[pos:pos + c] = val
        pos += c
        val = 1 - val
    return flat.reshape((height, width), order="F")


def decode_compressed_rle(counts, height: int, width: int) -> np.ndarray:
    """
    Decode COCO 'compressed' RLE (counts = ascii string, LEB128-style varint per run).
    Pure-Python re-implementation of pycocotools' rleFrString, cross-validated
    against pycocotools.mask.decode on random masks (see test_rle_decoder.py).
    Uses pycocotools directly if it's installed (faster), falls back otherwise.
    """
    try:
        from pycocotools import mask as maskUtils
        rle = {"size": [height, width],
               "counts": counts.encode("utf-8") if isinstance(counts, str) else counts}
        return maskUtils.decode(rle)
    except ImportError:
        pass

    if isinstance(counts, str):
        counts = counts.encode("utf-8")
    cnts_list = []
    p = 0
    m = 0
    while p < len(counts):
        x = 0
        k = 0
        more = 1
        while more:
            c = counts[p] - 48
            p += 1
            x |= (c & 0x1f) << (5 * k)
            more = c & 0x20
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if m > 2:
            x += cnts_list[m - 2]
        cnts_list.append(x)
        m += 1

    flat = np.zeros(height * width, dtype=np.uint8)
    pos = 0
    val = 0
    for c in cnts_list:
        c = max(c, 0)
        flat[pos:pos + c] = val
        pos += c
        val = 1 - val
    return flat.reshape((height, width), order="F")


def segmentation_to_mask(segmentation, width: int, height: int) -> Image.Image:
    """Dispatch to polygon / uncompressed-RLE / compressed-RLE decoding as appropriate."""
    if isinstance(segmentation, list):
        return polygon_mask(segmentation, width, height)

    if isinstance(segmentation, dict):
        size = segmentation.get("size", [height, width])
        h, w = size[0], size[1]
        counts = segmentation["counts"]
        if isinstance(counts, list):
            arr = decode_uncompressed_rle(counts, h, w)
        else:
            arr = decode_compressed_rle(counts, h, w)
        return Image.fromarray((arr * 255).astype(np.uint8))

    raise ValueError(f"Unrecognized segmentation type: {type(segmentation)}")


def crop_instance(image: Image.Image, mask: Image.Image, bbox, padding: int, background: str):
    x, y, w, h = bbox
    img_w, img_h = image.size

    x0 = max(0, int(x) - padding)
    y0 = max(0, int(y) - padding)
    x1 = min(img_w, int(x + w) + padding)
    y1 = min(img_h, int(y + h) + padding)

    img_crop = image.crop((x0, y0, x1, y1)).convert("RGB")
    mask_crop = mask.crop((x0, y0, x1, y1))

    if background == "transparent":
        rgba = img_crop.convert("RGBA")
        rgba.putalpha(mask_crop)
        return rgba

    bg_color = (0, 0, 0) if background == "black" else (255, 255, 255)
    bg = Image.new("RGB", img_crop.size, bg_color)
    bg.paste(img_crop, mask=mask_crop)
    return bg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("coco_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--images-dir", type=Path, default=None,
                         help="Directory containing the actual image files. "
                              "Defaults to the COCO json's parent directory.")
    parser.add_argument("--background", choices=["transparent", "black", "white"], default="transparent")
    parser.add_argument("--padding", type=int, default=0, help="Extra pixels around the bbox crop on each side.")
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

    # group annotations by image so each source image is only opened once
    anns_by_image = defaultdict(list)
    for ann in data.get("annotations", []):
        anns_by_image[ann["image_id"]].append(ann)

    output_dir.mkdir(parents=True, exist_ok=True)
    for cat_id, cat_name in cat_lookup.items():
        (output_dir / cat_name).mkdir(parents=True, exist_ok=True)

    stats = defaultdict(int)
    missing_images = []
    skipped_bad = 0

    for img_id, anns in anns_by_image.items():
        img_info = images.get(img_id)
        if img_info is None:
            continue

        src_path = find_image_path(img_info["file_name"], images_dir)
        if src_path is None:
            missing_images.append(img_info["file_name"])
            continue

        image = Image.open(src_path)
        img_w, img_h = image.size
        stem = src_path.stem

        for ann in anns:
            seg = ann.get("segmentation")
            bbox = ann.get("bbox")
            if not seg or not bbox:
                skipped_bad += 1
                continue

            try:
                mask = segmentation_to_mask(seg, img_w, img_h)
            except (ValueError, KeyError):
                skipped_bad += 1
                continue

            crop = crop_instance(image, mask, bbox, args.padding, args.background)

            class_name = cat_lookup.get(ann["category_id"], f"unknown_id_{ann['category_id']}")
            dest_dir = output_dir / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{stem}_ann{ann['id']}.png"
            crop.save(dest_dir / out_name)
            stats[class_name] += 1

    total = sum(stats.values())
    print(f"Saved {total} cropped instances into {len(cat_lookup)} class folders under {output_dir}\n")
    for cat_id, cat_name in cat_lookup.items():
        print(f"  {cat_name}: {stats.get(cat_name, 0)}")

    if skipped_bad:
        print(f"Note: skipped {skipped_bad} annotation(s) with missing/unrecognized segmentation or bbox data.")
    if missing_images:
        print(f"\nWARNING: {len(missing_images)} image file(s) not found under {images_dir} "
              f"(use --images-dir to point at the right folder):")
        for fn in missing_images[:20]:
            print(f"  {fn}")


if __name__ == "__main__":
    main()
