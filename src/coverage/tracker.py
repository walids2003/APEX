"""
TRACK 5 — Zone coverage from video. PURE LOGIC, no extra training (DRY):
the segmentation model already tells us which parts are visible per frame;
coverage = temporal smoothing + zone bookkeeping on top.

Tested heavily in tests/test_coverage.py — this is rule code, rules get bugs.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from utils.common import Schema


@dataclass
class FrameObservation:
    """What the seg model saw in one frame: {class_name: area_fraction}."""
    t: float
    part_areas: dict[str, float]


@dataclass
class CoverageTracker:
    schema: Schema
    window: deque = field(default_factory=deque)
    zone_frame_counts: Counter = field(default_factory=Counter)
    timeline: list[tuple[float, str | None]] = field(default_factory=list)

    def __post_init__(self):
        cfg = self.schema.coverage_cfg
        self.min_area = cfg["min_part_area_frac"]
        self.win_size = cfg["smoothing_window"]
        self.min_frames = cfg["min_zone_frames"]
        self.part_to_zones: dict[str, list[str]] = {}
        for z in self.schema.zones:
            for p in z["parts"]:
                self.part_to_zones.setdefault(p, []).append(z["name"])

    # ---------------------------------------------------------------- core
    def _raw_zone(self, obs: FrameObservation) -> str | None:
        """Zone whose visible parts cover the most area this frame."""
        zone_area: Counter = Counter()
        for part, area in obs.part_areas.items():
            if area < self.min_area:
                continue
            for zone in self.part_to_zones.get(part, []):
                zone_area[zone] += area
        if not zone_area:
            return None
        return zone_area.most_common(1)[0][0]

    def update(self, obs: FrameObservation) -> str | None:
        """Feed one frame; returns smoothed current zone (majority over window)."""
        self.window.append(self._raw_zone(obs))
        if len(self.window) > self.win_size:
            self.window.popleft()
        votes = Counter(z for z in self.window if z is not None)
        smoothed = votes.most_common(1)[0][0] if votes else None
        if smoothed is not None:
            self.zone_frame_counts[smoothed] += 1
        self.timeline.append((obs.t, smoothed))
        return smoothed

    # ------------------------------------------------------------- results
    def covered_zones(self) -> set[str]:
        return {z for z, n in self.zone_frame_counts.items() if n >= self.min_frames}

    def missed_zones(self) -> list[str]:
        all_zones = [z["name"] for z in self.schema.zones]
        covered = self.covered_zones()
        return [z for z in all_zones if z not in covered]

    def summary(self) -> dict:
        all_zones = [z["name"] for z in self.schema.zones]
        return {
            "zones_total": len(all_zones),
            "zones_covered": sorted(self.covered_zones()),
            "zones_missed": self.missed_zones(),
            "coverage_pct": round(100 * len(self.covered_zones()) / len(all_zones), 1),
            "frames_per_zone": dict(self.zone_frame_counts),
        }
