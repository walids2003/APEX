"""Shared utilities. Every module imports schema through here — never re-parse YAML elsewhere."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "configs" / "schema.yaml"


@dataclass(frozen=True)
class Schema:
    raw: dict
    part_names: list[str] = field(default_factory=list)
    item_names: list[str] = field(default_factory=list)
    hazard_names: list[str] = field(default_factory=list)

    @property
    def all_class_names(self) -> list[str]:
        """Single flat class list used by detector/segmenter. Order matters: stable IDs."""
        return self.part_names + self.item_names + self.hazard_names

    def class_id(self, name: str) -> int:
        return self.all_class_names.index(name)

    @property
    def zones(self) -> list[dict]:
        return self.raw["zones"]

    @property
    def checklist(self) -> list[dict]:
        return self.raw["checklist"]

    @property
    def items(self) -> list[dict]:
        return self.raw["items"]

    @property
    def coverage_cfg(self) -> dict:
        return self.raw["coverage"]

    @property
    def anomaly_cfg(self) -> dict:
        return self.raw["anomaly"]


def load_schema(path: Path = SCHEMA_PATH) -> Schema:
    raw = yaml.safe_load(path.read_text())
    return Schema(
        raw=raw,
        part_names=[p["name"] for p in raw["parts"]],
        item_names=[i["name"] for i in raw["items"]],
        hazard_names=[h["name"] for h in raw["hazards"]],
    )


# ---------------------------------------------------------------- COCO I/O
def empty_coco(schema: Schema) -> dict:
    return {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i, "name": n} for i, n in enumerate(schema.all_class_names)
        ],
    }


def save_coco(coco: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coco, indent=2))


def load_coco(path: Path) -> dict:
    return json.loads(path.read_text())


def split_coco(coco: dict, val_frac: float = 0.15, seed: int = 42) -> tuple[dict, dict]:
    """Deterministic image-level split. Never split annotations of one image."""
    rng = random.Random(seed)
    images = list(coco["images"])
    rng.shuffle(images)
    n_val = max(1, int(len(images) * val_frac))
    val_ids = {im["id"] for im in images[:n_val]}

    def subset(keep_val: bool) -> dict:
        ids = val_ids if keep_val else {im["id"] for im in images} - val_ids
        return {
            "categories": coco["categories"],
            "images": [im for im in coco["images"] if im["id"] in ids],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
        }

    return subset(False), subset(True)
