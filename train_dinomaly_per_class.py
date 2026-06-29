#!/usr/bin/env python3
"""
Train one Dinomaly (DINOv2-based) anomaly model per class folder.

This mirrors train_patchcore_per_class.py (same Folder datamodule, per-class
loop, TORCH export) but swaps the model to Dinomaly, which is the SUPPORTED way
to use DINOv2 features in anomalib. Unlike PatchCore (one forward pass, no
training), Dinomaly trains a decoder, so it needs real epochs.

Outputs (same layout as the PatchCore trainer, so calibrate_thresholds.py works
unchanged — just point --models-root at this output dir):
    <output_dir>/<class_name>/weights/torch/model.pt

IMPORTANT for a 6 GB GPU:
  - Uses the SMALL DINOv2 encoder by default (base/large will likely OOM).
  - image-size must be a multiple of 14 (DINOv2 patch size). Default 448.
  - Keep batch-size small (default 4).

TEST ON ONE PART FIRST (don't retrain all 25 blind):
    python train_dinomaly_per_class.py \
        "data/synthetic/batch02_crops" models/dinomaly \
        --classes aileron_left --max-epochs 30

Then compare its AUROC to PatchCore's:
    python calibrate_thresholds.py \
        --models-root models/dinomaly \
        --normal-root "data/synthetic/batch02_crops" \
        --anomaly-root data/anomaly/full/defect \
        --classes aileron_left --policy f1 \
        --out /tmp/dino_thr.yaml --report /tmp/dino_report.md
"""
import argparse
import gc
import random
import shutil
import sys
import tempfile
from pathlib import Path

import torch

from anomalib.data import Folder
from anomalib.data.utils.split import TestSplitMode, ValSplitMode
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Dinomaly

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")
torch.set_float32_matmul_precision("medium")


def list_images(folder: Path) -> list[Path]:
    return [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]


def make_subsampled_dir(image_paths: list[Path], max_images: int, seed: int = 42):
    chosen = image_paths
    if max_images > 0 and len(image_paths) > max_images:
        chosen = random.Random(seed).sample(image_paths, max_images)
    tmp_dir = Path(tempfile.mkdtemp(prefix="dinomaly_subset_"))
    for src in chosen:
        (tmp_dir / src.name).symlink_to(src.resolve())
    return tmp_dir, chosen


def train_one_class(class_dir: Path, output_dir: Path, args) -> dict:
    class_name = class_dir.name
    all_images = list_images(class_dir)
    n_total = len(all_images)
    result = {"class": class_name, "n_total": n_total, "n_used": 0, "status": None}

    if n_total < args.min_images:
        result["status"] = f"SKIPPED (only {n_total} images, need >= {args.min_images})"
        return result

    tmp_dir, chosen = make_subsampled_dir(all_images, args.max_images_per_class)
    result["n_used"] = len(chosen)

    model = engine = datamodule = None
    try:
        datamodule = Folder(
            name=class_name,
            root=tmp_dir,
            normal_dir=".",
            test_split_mode=TestSplitMode.NONE,
            val_split_mode=ValSplitMode.FROM_TRAIN,
            val_split_ratio=0.15,
            train_batch_size=min(args.batch_size, len(chosen)),
            eval_batch_size=min(args.batch_size, len(chosen)),
            num_workers=args.num_workers,
            seed=42,
        )

        # image-size must be divisible by 14 for DINOv2.
        pre_processor = Dinomaly.configure_pre_processor(
            image_size=(args.image_size, args.image_size))
        model_kwargs = {"pre_processor": pre_processor}
        if args.encoder:
            model_kwargs["encoder_name"] = args.encoder
        model = Dinomaly(**model_kwargs)

        class_output_dir = output_dir / class_name
        engine = Engine(
            default_root_dir=str(class_output_dir),
            max_epochs=args.max_epochs,
            accelerator=args.accelerator,
            devices=1,
            logger=False,
            enable_progress_bar=True,
        )
        engine.fit(model=model, datamodule=datamodule)

        export_path = engine.export(
            model=model, export_type=ExportType.TORCH,
            export_root=str(class_output_dir))
        result["export_path"] = str(export_path) if export_path else None
        result["status"] = "OK"

    except Exception as e:
        result["status"] = f"FAILED: {type(e).__name__}: {e}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        del model, engine, datamodule
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("crops_root", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--encoder", default="dinov2reg_vit_small_14",
                   help="DINOv2 encoder. small fits 6GB; base/large likely OOM. "
                        "Set empty to use Dinomaly's default.")
    p.add_argument("--image-size", type=int, default=448,
                   help="Must be a multiple of 14 (DINOv2 patch size).")
    p.add_argument("--max-epochs", type=int, default=50)
    p.add_argument("--min-images", type=int, default=15)
    p.add_argument("--max-images-per-class", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--accelerator", default="auto")
    p.add_argument("--classes", default=None,
                   help="Comma-separated subset of class folders. Default: all.")
    args = p.parse_args()

    if args.image_size % 14 != 0:
        sys.exit(f"--image-size must be a multiple of 14 (got {args.image_size})")

    crops_root = args.crops_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not crops_root.exists():
        sys.exit(f"Crops directory not found: {crops_root}")

    class_dirs = sorted([d for d in crops_root.iterdir() if d.is_dir()])
    if args.classes:
        wanted = set(args.classes.split(","))
        class_dirs = [d for d in class_dirs if d.name in wanted]
    if not class_dirs:
        sys.exit(f"No class subfolders found under {crops_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training Dinomaly on {len(class_dirs)} classes "
          f"(encoder={args.encoder or 'default'}, img={args.image_size}, "
          f"epochs={args.max_epochs})\n")

    results = []
    for class_dir in class_dirs:
        print(f"=== {class_dir.name} ===")
        res = train_one_class(class_dir, output_dir, args)
        results.append(res)
        print(f"  status: {res['status']}")
        if res.get("export_path"):
            print(f"  exported: {res['export_path']}")
        print()

    print("\n=== Summary ===")
    for res in results:
        print(f"  {res['class']:<25} total={res['n_total']:<5} "
              f"used={res['n_used']:<5} {res['status']}")


if __name__ == "__main__":
    main()
