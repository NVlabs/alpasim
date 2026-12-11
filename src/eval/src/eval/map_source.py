# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The vector map each ego pose of a rollout is scored against."""

import numpy as np
from alpasim_utils import geometry
from trajdata.maps import VectorMap

from eval.data import AggregationType, MetricReturn, SimulationResult
from eval.online_map import OnlineMap, SelectionReason
from eval.schema import OnlineMapConfig


class StaticMapSource:
    """Every pose uses the scene's static vector map."""

    # A static map has no snapshots.
    snapshot_timestamp_us: int | None = None

    def __init__(self, vec_map: VectorMap) -> None:
        self._vec_map = vec_map

    def map_at(self, timestamp_us: int, ego_pose: geometry.Pose) -> VectorMap:
        return self._vec_map

    def diagnostics(self, timestamps_us: list[int]) -> list[MetricReturn]:
        return []


class OnlineMapSource:
    """Each pose uses the online snapshot recorded nearest the ego rig.

    Selection carries continuity from one ``map_at`` call to the next, so each rollout
    and each consumer needs its own source, called in time order. Every call records
    the ``online_map_*`` selection diagnostics for its pose.
    """

    def __init__(
        self,
        online_map: OnlineMap,
        cfg: OnlineMapConfig,
        ego_coords_rig_to_aabb_center: geometry.Pose,
    ) -> None:
        self._online_map = online_map
        self._cfg = cfg
        self._aabb_to_rig = ego_coords_rig_to_aabb_center.inverse()
        self._previous_index: int | None = None
        # The usable snapshot the last ``map_at`` call selected; None when none covered the pose.
        self.snapshot_timestamp_us: int | None = None
        self._observed: list[float] = []
        self._snapshot_timestamps_us: list[float] = []
        self._distances_m: list[float] = []
        self._reasons: list[float] = []

    def map_at(self, timestamp_us: int, ego_pose: geometry.Pose) -> VectorMap | None:
        """Return the selected snapshot; None if no snapshot with lanes or road edges
        covers the pose."""
        rig_pose = ego_pose @ self._aabb_to_rig
        selection = self._online_map.select_snapshot(
            np.asarray(rig_pose.vec3), timestamp_us, self._previous_index, self._cfg
        )
        index = selection.index
        vector_map = self._online_map.vector_map(index) if index is not None else None
        observed = vector_map is not None and bool(
            vector_map.lanes or vector_map.road_edges
        )
        if index is not None:
            self._previous_index = index
        self.snapshot_timestamp_us = (
            int(self._online_map.timestamps_us[index]) if observed else None
        )
        self._observed.append(float(observed))
        self._snapshot_timestamps_us.append(
            float(self._online_map.timestamps_us[index])
            if index is not None
            else float("nan")
        )
        self._distances_m.append(selection.distance_m)
        self._reasons.append(
            float(
                SelectionReason.UNOBSERVED
                if index is not None and not observed
                else selection.reason
            )
        )
        return vector_map if observed else None

    def diagnostics(self, timestamps_us: list[int]) -> list[MetricReturn]:
        """Per-pose selection diagnostics, one value per ``map_at`` call."""
        return [
            MetricReturn(
                name=name,
                values=values,
                valid=[bool(np.isfinite(v)) for v in values],
                timestamps_us=timestamps_us,
                time_aggregation=aggregation,
            )
            for name, values, aggregation in [
                ("online_map_coverage", self._observed, AggregationType.MEAN),
                (
                    "online_map_snapshot_timestamp_us",
                    self._snapshot_timestamps_us,
                    AggregationType.LAST,
                ),
                (
                    "online_map_snapshot_distance_m",
                    self._distances_m,
                    AggregationType.MAX,
                ),
                ("online_map_selection_reason", self._reasons, AggregationType.LAST),
            ]
        ]


MapSource = StaticMapSource | OnlineMapSource


def map_source_for(
    simulation_result: SimulationResult, cfg: OnlineMapConfig
) -> MapSource | None:
    """Choose a rollout's map source: its online map when it has one, else its static
    map; None without either."""
    if simulation_result.online_map is not None:
        return OnlineMapSource(
            simulation_result.online_map,
            cfg,
            simulation_result.ego_coords_rig_to_aabb_center,
        )
    if simulation_result.vec_map is not None:
        return StaticMapSource(simulation_result.vec_map)
    return None
