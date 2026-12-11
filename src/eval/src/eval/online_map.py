# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Artifact-bound online map observations in the simulation's local frame."""

import gzip
import json
from dataclasses import dataclass, field
from enum import IntEnum
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from trajdata.maps import VectorMap
from trajdata.maps.map_kdtree import RoadEdgeKDTree
from trajdata.maps.vec_map_elements import MapElementType, Polyline, RoadEdge, RoadLane

from eval.schema import OnlineMapConfig


class SelectionReason(IntEnum):
    SELECTED = 0
    TIME = 1
    DISTANCE = 2
    ELEVATION = 3
    AMBIGUOUS = 4
    UNOBSERVED = 5


@dataclass(frozen=True)
class MapSelection:
    index: int | None
    distance_m: float
    reason: SelectionReason


def _validate_polyline_points(value: list) -> np.ndarray:
    """Validate finite XYZ samples before building spatial indices."""
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("Online map polylines must contain at least two XYZ points")
    if not np.isfinite(points).all():
        raise ValueError("Online map coordinates must be finite")
    return points


@dataclass
class OnlineMap:
    timestamps_us: np.ndarray
    rig_positions_local: np.ndarray
    snapshots: list[dict]
    valid_time_range_us: tuple[int, int]
    provenance: dict
    _maps: dict[int, VectorMap] = field(default_factory=dict, init=False)
    _index: cKDTree = field(init=False)

    def __post_init__(self):
        self._index = cKDTree(self.rig_positions_local[:, :2])

    @classmethod
    @lru_cache(maxsize=1)
    def load(cls, path: Path, artifact_uuid: str, scene_id: str) -> "OnlineMap":
        """Load and validate an immutable sidecar; reuse the last artifact per worker."""
        with gzip.open(path, "rt") as stream:
            payload = json.load(stream)
        if payload["schema_version"] != 1 or payload["coordinate_frame"] != "local":
            raise ValueError("Unsupported online map schema or coordinate frame")
        if (payload["artifact_uuid"], payload["scene_id"]) != (artifact_uuid, scene_id):
            raise ValueError("Online map artifact/scene identity mismatch")
        snapshots = payload["snapshots"]
        times = np.asarray([s["timestamp_us"] for s in snapshots], dtype=np.int64)
        positions = np.asarray(
            [s["rig_position_local"] for s in snapshots], dtype=float
        )
        if not len(times) or np.any(np.diff(times) <= 0):
            raise ValueError(
                "Online map timestamps must be nonempty and strictly increasing"
            )
        if positions.shape != (len(times), 3) or not np.isfinite(positions).all():
            raise ValueError("Online map rig positions must be finite XYZ coordinates")
        bounds = tuple(payload["valid_time_range_us"])
        if len(bounds) != 2 or not times[0] <= bounds[0] <= bounds[1] <= times[-1]:
            raise ValueError("Online map time bounds exceed observation support")
        # Validate every snapshot before scoring; malformed late frames cannot disappear
        # inside the scorer group's exception handler as a missing offroad metric.
        for snapshot in snapshots:
            for lane in snapshot["lanes"]:
                for side in ("center", "left", "right"):
                    _validate_polyline_points(lane[side])
            for edge in snapshot["road_edges"]:
                _validate_polyline_points(edge)
        return cls(times, positions, snapshots, bounds, payload["provenance"])

    def select_snapshot(
        self,
        rig_position_local: np.ndarray,
        timestamp_us: int,
        previous_index: int | None,
        cfg: OnlineMapConfig,
    ) -> MapSelection:
        """Select a nearby observation, rejecting unsupported or ambiguous visits."""
        if (
            not self.valid_time_range_us[0]
            <= timestamp_us
            <= self.valid_time_range_us[1]
        ):
            return MapSelection(None, float("nan"), SelectionReason.TIME)
        nearest_distance, _ = self._index.query(rig_position_local[:2])
        candidates = np.array(
            sorted(
                self._index.query_ball_point(rig_position_local[:2], cfg.max_distance_m)
            ),
            dtype=int,
        )
        if not len(candidates):
            return MapSelection(None, float(nearest_distance), SelectionReason.DISTANCE)
        candidates = candidates[
            np.abs(self.rig_positions_local[candidates, 2] - rig_position_local[2])
            <= cfg.max_elevation_delta_m
        ]
        if not len(candidates):
            return MapSelection(
                None, float(nearest_distance), SelectionReason.ELEVATION
            )
        groups = np.split(
            candidates,
            np.flatnonzero(np.diff(self.timestamps_us[candidates]) > cfg.revisit_gap_us)
            + 1,
        )
        if len(groups) > 1:
            if previous_index is None:
                return MapSelection(
                    None, float(nearest_distance), SelectionReason.AMBIGUOUS
                )
            connected = [
                g
                for g in groups
                if np.min(
                    np.abs(self.timestamps_us[g] - self.timestamps_us[previous_index])
                )
                <= cfg.revisit_gap_us
            ]
            if len(connected) != 1:
                return MapSelection(
                    None, float(nearest_distance), SelectionReason.AMBIGUOUS
                )
            candidates = connected[0]
        distances = np.linalg.norm(
            self.rig_positions_local[candidates, :2] - rig_position_local[:2], axis=1
        )
        best = int(np.argmin(distances))
        selected = int(candidates[best])
        if previous_index is not None and previous_index in candidates:
            previous_distance = float(
                np.linalg.norm(
                    self.rig_positions_local[previous_index, :2]
                    - rig_position_local[:2]
                )
            )
            if previous_distance <= distances[best] + cfg.hysteresis_m:
                return MapSelection(
                    previous_index, previous_distance, SelectionReason.SELECTED
                )
        return MapSelection(selected, float(distances[best]), SelectionReason.SELECTED)

    def vector_map(self, index: int) -> VectorMap:
        """Build search indices only for geometry present in the selected snapshot."""
        if index not in self._maps:
            vector_map = VectorMap(f"online:{self.timestamps_us[index]}")
            for i, lane in enumerate(self.snapshots[index]["lanes"]):
                vector_map.add_map_element(
                    RoadLane(
                        id=str(i),
                        center=Polyline(np.asarray(lane["center"])).interpolate(
                            max_dist=2.0
                        ),
                        left_edge=Polyline(np.asarray(lane["left"])).interpolate(
                            max_dist=2.0
                        ),
                        right_edge=Polyline(np.asarray(lane["right"])).interpolate(
                            max_dist=2.0
                        ),
                    )
                )
            for i, edge in enumerate(self.snapshots[index]["road_edges"]):
                vector_map.add_map_element(
                    RoadEdge(
                        id=str(i),
                        polyline=Polyline(np.asarray(edge)).interpolate(max_dist=2.0),
                    )
                )
            vector_map.__post_init__()
            if vector_map.lanes:
                vector_map.compute_search_indices()
            elif vector_map.road_edges:
                vector_map.search_kdtrees = {
                    MapElementType.ROAD_EDGE: RoadEdgeKDTree(vector_map)
                }
            self._maps[index] = vector_map
        return self._maps[index]


def load_online_map(cfg: OnlineMapConfig, metadata, required: bool) -> OnlineMap | None:
    """Load the sidecar of an exact clip artifact.

    A missing sidecar raises when `required`, otherwise returns `None`.
    """
    if cfg.directory is None:
        raise ValueError("Online map directory must be configured before loading")
    if not np.isfinite(
        [cfg.max_distance_m, cfg.max_elevation_delta_m, cfg.hysteresis_m]
    ).all():
        raise ValueError("Online map selection thresholds must be finite")
    if (
        cfg.max_distance_m <= 0
        or cfg.max_elevation_delta_m <= 0
        or cfg.hysteresis_m < 0
        or cfg.revisit_gap_us <= 0
    ):
        raise ValueError("Invalid online map selection thresholds")
    if not metadata.scene.source.HasField("clip"):
        raise ValueError("Online map evaluation requires a clip artifact")
    clip = metadata.scene.source.clip
    path = find_online_map(cfg.directory, clip.clip_id, clip.usdz_uuid)
    if path is None:
        if not required:
            return None
        raise FileNotFoundError(
            f"No online map for {_scene_id(clip.clip_id)}/{clip.usdz_uuid} "
            f"under {cfg.directory}"
        )
    return OnlineMap.load(path, clip.usdz_uuid, _scene_id(clip.clip_id))


def _scene_id(clip_id: str) -> str:
    return clip_id if clip_id.startswith("clipgt-") else f"clipgt-{clip_id}"


def find_online_map(directory: str, clip_id: str, artifact_uuid: str) -> Path | None:
    """Return the sidecar file of an exact clip artifact under `directory`, or None."""
    if not artifact_uuid or Path(artifact_uuid).name != artifact_uuid:
        raise ValueError("Online map evaluation requires an artifact UUID")
    scene_id = _scene_id(clip_id)
    if Path(scene_id).name != scene_id:
        raise ValueError("Online map evaluation requires a safe scene ID")
    filename = f"{artifact_uuid}.online_map.json.gz"
    root = Path(directory)
    # Flat extraction outputs and per-scene datasets share exact artifact identity.
    paths = [p for p in (root / filename, root / scene_id / filename) if p.is_file()]
    if len(paths) > 1:
        raise ValueError(f"Ambiguous online map locations for {artifact_uuid}: {paths}")
    return paths[0] if paths else None
