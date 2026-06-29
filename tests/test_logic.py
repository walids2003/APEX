"""Tests for the rule/logic layer — the part that silently breaks.
Run: pytest tests/ -v
Model-dependent code (YOLO/anomalib/BlenderProc) is integration-tested by
running the actual pipelines; here we test everything that's pure logic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from coverage.tracker import CoverageTracker, FrameObservation  # noqa: E402
from pipeline.run_inspection import evaluate_checklist  # noqa: E402
from utils.common import empty_coco, load_schema, split_coco  # noqa: E402


@pytest.fixture(scope="module")
def schema():
    return load_schema()


# ----------------------------------------------------------------- schema
def test_schema_classes_unique(schema):
    names = schema.all_class_names
    assert len(names) == len(set(names)), "duplicate class names in schema"


def test_schema_zone_parts_exist(schema):
    for z in schema.zones:
        for p in z["parts"]:
            assert p in schema.part_names, f"zone {z['name']} references unknown part {p}"


def test_schema_checklist_references_valid(schema):
    item_names = set(schema.item_names)
    hazard_names = set(schema.hazard_names)
    zone_names = {z["name"] for z in schema.zones}
    for c in schema.checklist:
        assert c["zone"] in zone_names, f"{c['id']}: unknown zone"
        if c["method"] == "item_absent":
            assert c["item"] in item_names, f"{c['id']}: unknown item"
        if c["method"] == "hazard_absent":
            assert c["hazard"] in hazard_names, f"{c['id']}: unknown hazard"


def test_anomaly_parts_are_parts(schema):
    for p in schema.anomaly_cfg["parts_with_models"]:
        assert p in schema.part_names


# ------------------------------------------------------------------- coco
def test_split_coco_no_leakage(schema):
    coco = empty_coco(schema)
    coco["images"] = [{"id": i, "file_name": f"{i}.jpg", "width": 10, "height": 10}
                      for i in range(20)]
    coco["annotations"] = [{"id": i, "image_id": i % 20, "category_id": 0,
                            "bbox": [0, 0, 1, 1]} for i in range(40)]
    train, val = split_coco(coco, val_frac=0.25)
    train_ids = {im["id"] for im in train["images"]}
    val_ids = {im["id"] for im in val["images"]}
    assert not train_ids & val_ids, "image leaked between splits"
    assert len(train_ids) + len(val_ids) == 20
    for a in val["annotations"]:
        assert a["image_id"] in val_ids


def test_split_coco_deterministic(schema):
    coco = empty_coco(schema)
    coco["images"] = [{"id": i, "file_name": f"{i}.jpg"} for i in range(10)]
    coco["annotations"] = []
    t1, v1 = split_coco(coco, seed=7)
    t2, v2 = split_coco(coco, seed=7)
    assert [i["id"] for i in v1["images"]] == [i["id"] for i in v2["images"]]


# --------------------------------------------------------------- coverage
def _feed(tracker, zone_part, n, area=0.1, start_t=0.0):
    for k in range(n):
        tracker.update(FrameObservation(t=start_t + k, part_areas={zone_part: area}))


def test_coverage_basic_zone_covered(schema):
    tr = CoverageTracker(schema)
    _feed(tr, "propeller", 30)               # nose zone, plenty of frames
    assert "nose" in tr.covered_zones()
    assert "tail" in tr.missed_zones()


def test_coverage_tiny_parts_ignored(schema):
    tr = CoverageTracker(schema)
    _feed(tr, "propeller", 30, area=0.001)   # below min_part_area_frac
    assert tr.covered_zones() == set()


def test_coverage_smoothing_kills_one_frame_ghost(schema):
    tr = CoverageTracker(schema)
    # mostly tail, single nose ghost frame in the middle
    _feed(tr, "rudder", 10)
    tr.update(FrameObservation(t=10, part_areas={"propeller": 0.5}))
    _feed(tr, "rudder", 10, start_t=11)
    # ghost never wins the majority vote -> nose accumulates no smoothed frames
    assert tr.zone_frame_counts.get("nose", 0) == 0


def test_coverage_insufficient_frames_not_covered(schema):
    tr = CoverageTracker(schema)
    _feed(tr, "propeller", schema.coverage_cfg["min_zone_frames"] - 1)
    assert "nose" not in tr.covered_zones()


def test_coverage_empty_frames_safe(schema):
    tr = CoverageTracker(schema)
    for k in range(5):
        tr.update(FrameObservation(t=k, part_areas={}))
    assert tr.summary()["coverage_pct"] == 0.0


# --------------------------------------------------------------- checklist
def _findings(covered, items=None, hazards=None, anomalies=None):
    return {
        "coverage": {"zones_covered": covered, "zones_missed": [],
                     "coverage_pct": 100.0},
        "items_detected": items or {},
        "hazards_detected": hazards or {},
        "anomalies": anomalies or {},
    }


def test_checklist_item_present_fails(schema):
    f = _findings(["left_wing"], items={"pitot_cover": 12})
    res = {c["id"]: c for c in evaluate_checklist(f, schema)}
    assert res["CHK05"]["status"] == "FAIL"


def test_checklist_item_absent_passes(schema):
    f = _findings(["left_wing"])
    res = {c["id"]: c for c in evaluate_checklist(f, schema)}
    assert res["CHK05"]["status"] == "PASS"


def test_checklist_uncovered_zone_is_not_inspected(schema):
    f = _findings([])                        # nothing covered
    for c in evaluate_checklist(f, schema):
        assert c["status"] == "NOT_INSPECTED"


def test_checklist_anomaly_flag_fails_zone(schema):
    f = _findings(["nose"], anomalies={"propeller": {"max_score": 0.9,
                                                     "n_checks": 4,
                                                     "flagged": True}})
    res = {c["id"]: c for c in evaluate_checklist(f, schema)}
    assert res["CHK01"]["status"] == "FAIL"


def test_checklist_anomaly_checked_clean_passes(schema):
    f = _findings(["nose"], anomalies={"propeller": {"max_score": 0.1,
                                                     "n_checks": 4,
                                                     "flagged": False}})
    res = {c["id"]: c for c in evaluate_checklist(f, schema)}
    assert res["CHK01"]["status"] == "PASS"


def test_checklist_anomaly_unchecked_is_not_inspected(schema):
    f = _findings(["nose"])                  # zone seen but no anomaly checks ran
    res = {c["id"]: c for c in evaluate_checklist(f, schema)}
    assert res["CHK01"]["status"] == "NOT_INSPECTED"
