#!/usr/bin/env python3
"""
Train one PatchCore anomaly detection model per class folder.

Expects a directory structure like:
    <crops_root>/
        spinner/        *.png
        nose_gear/      *.png
        chocks/         *.png
        ...

Each subfolder is treated as containing only NORMAL (defect-free)
images of that part/class.

By default this script:
  - Does NOT run anomalib's synthetic-anomaly test split. It was found
    to fail (empty batches -> crashes) on this dataset, and even when
    it works it's only measuring "can the model spot a cut-paste
    perturbation", not a real defect. Pass --with-synthetic-test to
    re-enable it if you want to debug/use it anyway.
  - Caps each class to --max-images-per-class (default 300) training
    images, randomly subsampled. PatchCore's coreset-selection step
    needs to hold embeddings for every patch across every training
    image at once before subsampling, and on a 6GB GPU a class with
    ~1000 full-res images can blow past available VRAM. 300 is already
    generous relative to typical per-category PatchCore training sizes.

For each class, this produces:
    <output_dir>/<class_name>/weights/torch/model.pt   (exported checkpoint)
    <output_dir>/<class_name>/...                       (lightning logs/checkpoints)

Usage:
    python train_patchcore_per_class.py /path/to/batch02_crops /path/to/models/patchcore \
        [--backbone wide_resnet50_2] [--image-size 256] [--coreset-ratio 0.1] \
        [--min-images 15] [--max-images-per-class 300] [--with-synthetic-test] \
        [--accelerator auto] [--classes spinner,chocks]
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
from anomalib.models import Patchcore

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

torch.set_float32_matmul_precision("medium")


def list_images(folder: Path) -> list[Path]:
    return [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]


def make_subsampled_dir(image_paths: list[Path], max_images: int, seed: int = 42) -> tuple[Path, list[Path]]:
    """Symlink a random subset of image_paths into a fresh temp dir, return (temp_dir, chosen_paths)."""
    chosen = image_paths
    if max_images > 0 and len(image_paths) > max_images:
        rng = random.Random(seed)
        chosen = rng.sample(image_paths, max_images)

    tmp_dir = Path(tempfile.mkdtemp(prefix="patchcore_subset_"))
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

    model = None
    engine = None
    datamodule = None
    try:
        test_split_mode = TestSplitMode.SYNTHETIC if args.with_synthetic_test else TestSplitMode.NONE
        val_split_mode = ValSplitMode.SAME_AS_TEST if args.with_synthetic_test else ValSplitMode.FROM_TRAIN

        datamodule = Folder(
            name=class_name,
            root=tmp_dir,
            normal_dir=".",
            test_split_mode=test_split_mode,
            val_split_mode=val_split_mode,
            val_split_ratio=0.15,
            train_batch_size=min(args.batch_size, len(chosen)),
            eval_batch_size=min(args.batch_size, len(chosen)),
            num_workers=args.num_workers,
            seed=42,
        )

        pre_processor = Patchcore.configure_pre_processor(image_size=(args.image_size, args.image_size))
        model = Patchcore(
            backbone=args.backbone,
            coreset_sampling_ratio=args.coreset_ratio,
            pre_processor=pre_processor,
        )

        class_output_dir = output_dir / class_name
        engine = Engine(
            default_root_dir=str(class_output_dir),
            accelerator=args.accelerator,
            devices=1,
            logger=False,
            enable_progress_bar=False,
        )

        engine.fit(model=model, datamodule=datamodule)

        if args.with_synthetic_test:
            try:
                result["test_metrics"] = engine.test(model=model, datamodule=datamodule)
            except Exception as e:
                result["test_metrics"] = f"test failed (non-fatal): {e}"

        export_path = engine.export(
            model=model,
            export_type=ExportType.TORCH,
            export_root=str(class_output_dir),
        )
        result["export_path"] = str(export_path) if export_path else None
        result["status"] = "OK"

    except Exception as e:
        result["status"] = f"FAILED: {e}"

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        del model, engine, datamodule
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("crops_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--backbone", default="wide_resnet50_2")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--coreset-ratio", type=float, default=0.1)
    parser.add_argument("--min-images", type=int, default=15,
                         help="Skip classes with fewer than this many images.")
    parser.add_argument("--max-images-per-class", type=int, default=300,
                         help="Randomly subsample classes with more than this many images. 0 = no cap.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--with-synthetic-test", action="store_true",
                         help="Run anomalib's synthetic-anomaly test split after training (off by default, was unreliable on this dataset).")
    parser.add_argument("--accelerator", default="auto", help="'auto', 'gpu', or 'cpu'")
    parser.add_argument("--classes", default=None,
                         help="Comma-separated subset of class folder names to train. Default: all.")
    args = parser.parse_args()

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

    print(f"Training PatchCore on {len(class_dirs)} classes from {crops_root}\n")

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
        print(f"  {res['class']:<25} total={res['n_total']:<5} used={res['n_used']:<5} {res['status']}")


if __name__ == "__main__":
    main()
