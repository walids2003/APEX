#!/usr/bin/env python3
"""
Extract class (category) names from a COCO-format annotations JSON
and write them to a plain text file, one class per line.

Usage:
    python extract_classes.py /path/to/coco_annotations.json [output.txt]
"""
import json
import sys
from pathlib import Path


def extract_classes(coco_path: Path, out_path: Path) -> None:
    with coco_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    categories = data.get("categories", [])
    if not categories:
        sys.exit(f"No 'categories' field found in {coco_path}")

    categories.sort(key=lambda c: c.get("id", 0))

    # group names by id to detect collisions (same id, different name)
    by_id: dict[int, list[str]] = {}
    for c in categories:
        by_id.setdefault(c["id"], []).append(c["name"])

    conflicts = {cid: names for cid, names in by_id.items() if len(set(names)) > 1}

    # dedupe: one entry per id, keeping the first name seen for that id
    deduped = []
    seen_ids = set()
    for c in categories:
        if c["id"] in seen_ids:
            continue
        seen_ids.add(c["id"])
        deduped.append(c)

    with out_path.open("w", encoding="utf-8") as f:
        for c in deduped:
            f.write(c["name"] + "\n")

    print(f"Found {len(categories)} raw entries -> {len(deduped)} unique ids -> {out_path}")
    for c in deduped:
        flag = "  <-- ID COLLISION, check Blender export" if c["id"] in conflicts else ""
        print(f"  id={c['id']}: {c['name']}{flag}")

    if conflicts:
        print(f"\nWARNING: {len(conflicts)} category id(s) have conflicting names "
              f"(multiple distinct objects sharing one id):")
        for cid, names in conflicts.items():
            print(f"  id={cid}: {sorted(set(names))}")
        print("These need to be fixed at the source (Blender object naming) before "
              "training, since the id is what actually gets used for class assignment.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python extract_classes.py <coco_annotations.json> [output.txt]")

    coco_path = Path(sys.argv[1]).expanduser().resolve()
    out_path = Path(sys.argv[2]).expanduser().resolve() if len(sys.argv) > 2 else coco_path.parent / "classes.txt"

    if not coco_path.exists():
        sys.exit(f"File not found: {coco_path}")

    extract_classes(coco_path, out_path)
