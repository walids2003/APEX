"""Tests for calibration math and the frame iterator (pure logic, no models).
Run: pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from eval.calibrate_anomaly import auroc, best_threshold  # noqa: E402
from pipeline.run_inspection import iter_frames  # noqa: E402


# ------------------------------------------------------------------ auroc
def test_auroc_perfect_separation():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert auroc(labels, scores) == pytest.approx(1.0)


def test_auroc_inverted_is_zero():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert auroc(labels, scores) == pytest.approx(0.0)


def test_auroc_random_is_half():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    scores = rng.random(2000)            # independent of labels
    assert auroc(labels, scores) == pytest.approx(0.5, abs=0.05)


def test_auroc_handles_ties():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])   # all tied -> chance level
    assert auroc(labels, scores) == pytest.approx(0.5)


def test_auroc_single_class_is_nan():
    assert np.isnan(auroc(np.array([1, 1]), np.array([0.1, 0.9])))


# -------------------------------------------------------------- threshold
def test_best_threshold_separable():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thr, tpr, fpr = best_threshold(labels, scores)
    assert 0.3 < thr <= 0.7
    assert tpr == pytest.approx(1.0)
    assert fpr == pytest.approx(0.0)


def test_best_threshold_classifies_correctly():
    labels = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9, 0.2, 0.7])
    thr, _, _ = best_threshold(labels, scores)
    pred = scores >= thr
    assert (pred == labels.astype(bool)).all()


# ------------------------------------------------------------ iter_frames
def _write_img(path: Path, value: int):
    img = np.full((32, 32, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_iter_frames_image_folder(tmp_path):
    for i in range(3):
        _write_img(tmp_path / f"{i:03d}.jpg", i * 50)
    frames = list(iter_frames(tmp_path))
    assert len(frames) == 3
    # timestamps monotonically increasing; sorted by filename
    ts = [t for t, _ in frames]
    assert ts == sorted(ts)
    assert frames[0][1].mean() < frames[2][1].mean()


def test_iter_frames_recursive_and_png(tmp_path):
    (tmp_path / "sub").mkdir()
    _write_img(tmp_path / "a.jpg", 10)
    _write_img(tmp_path / "sub" / "b.png", 20)
    assert len(list(iter_frames(tmp_path))) == 2


def test_iter_frames_empty_dir_exits(tmp_path):
    with pytest.raises(SystemExit):
        list(iter_frames(tmp_path))


def test_iter_frames_missing_video_exits(tmp_path):
    with pytest.raises(SystemExit):
        list(iter_frames(tmp_path / "nope.mp4"))
