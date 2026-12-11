# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Footprint-based construction rules in the ASL local frame."""

import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon


@dataclass
class Region:
    id: str
    kind: str
    polygon_xy: list[list[float]]
    elevation_m: float
    source: str
    start_us: int | None = None
    end_us: int | None = None
    polygon: Polygon = field(init=False, repr=False)

    def __post_init__(self):
        if not self.id or not self.source or not math.isfinite(self.elevation_m):
            raise ValueError("Region ID, source and finite elevation are required")
        if self.kind not in {"keep_out", "drivable_area"}:
            raise ValueError(f"Unknown region kind: {self.kind}")
        if any(
            t is not None and type(t) is not int for t in (self.start_us, self.end_us)
        ):
            raise ValueError("Region bounds must be integer source timestamps")
        if (self.start_us is None) != (self.end_us is None) or (
            self.start_us is not None and self.start_us >= self.end_us
        ):
            raise ValueError("Specify a nonempty [start_us, end_us) or omit both")
        points = np.asarray(self.polygon_xy, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 3
            or not np.isfinite(points).all()
        ):
            raise ValueError("Region requires at least three finite XY vertices")
        self.polygon = Polygon(points)
        if not self.polygon.is_valid or self.polygon.area <= 0:
            raise ValueError("Region polygon must be simple with positive area")

    def active_at(self, ts: int, elevation_m: float, tolerance_m: float) -> bool:
        return abs(elevation_m - self.elevation_m) <= tolerance_m and (
            self.start_us is None or self.start_us <= ts < self.end_us
        )


def classify_regions(
    samples,
    length,
    width,
    regions,
    first_driven_us,
    elevation_tolerance,
):
    """Measure footprint overlap with active keep-outs at each driven sample."""
    if not all(math.isfinite(v) and v > 0 for v in (length, width)):
        raise ValueError("Physical ego length and width must be finite and positive")
    keep_outs = [region for region in regions if region.kind == "keep_out"]
    rows = []
    for sample in samples:
        ts = sample.timestamp_us
        if first_driven_us is not None and ts < first_driven_us:
            continue
        c, s = math.cos(sample.yaw_rad), math.sin(sample.yaw_rad)
        footprint = Polygon(
            [
                (sample.x + c * x - s * y, sample.y + s * x + c * y)
                for x, y in (
                    (length / 2, width / 2),
                    (-length / 2, width / 2),
                    (-length / 2, -width / 2),
                    (length / 2, -width / 2),
                )
            ]
        )
        overlaps = {}
        for region in keep_outs:
            if region.active_at(ts, sample.z, elevation_tolerance):
                area = region.polygon.intersection(footprint).area
                if area > 0:
                    overlaps[region.id] = area
        rows.append(dict(timestamp_us=ts, keep_out_overlap_m2=overlaps))
    return rows


def summarize_keep_out(rows):
    """Count only time bracketed by adjacent overlapping samples."""
    summaries = {}
    for i, row in enumerate(rows):
        for region_id, area in row["keep_out_overlap_m2"].items():
            summary = summaries.setdefault(
                region_id,
                dict(
                    first_overlap_us=row["timestamp_us"],
                    sample_count=0,
                    max_overlap_m2=0,
                    bracketed_duration_s=0,
                ),
            )
            summary["sample_count"] += 1
            summary["max_overlap_m2"] = max(summary["max_overlap_m2"], area)
            if i and region_id in rows[i - 1]["keep_out_overlap_m2"]:
                elapsed = (row["timestamp_us"] - rows[i - 1]["timestamp_us"]) / 1e6
                summary["bracketed_duration_s"] += elapsed
    return summaries
