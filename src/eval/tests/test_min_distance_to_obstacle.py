# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from types import SimpleNamespace

import numpy as np

from eval.data import RAABB, ActorPolygons, RenderableTrajectory
from eval.schema import EvalConfig
from eval.scorers.min_distance_to_obstacle import MinDistanceToObstacleScorer


def test_clearance_requires_vertical_overlap(default_eval_config: EvalConfig) -> None:
    timestamps = np.array([0, 1_000_000, 2_000_000], dtype=np.uint64)
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    box = RAABB(2.0, 2.0, 2.0, 0.0)

    def trajectory(x_local: float, heights_local: list[float]) -> RenderableTrajectory:
        positions_local = np.array([[x_local, 0.0, z] for z in heights_local])
        return RenderableTrajectory(timestamps, positions_local, rotations, box)

    polygons = ActorPolygons.from_actor_trajectories(
        {
            "EGO": trajectory(0.0, [0.0, 0.0, 0.0]),
            "overhead": trajectory(0.0, [5.0, 5.0, 5.0]),
            "nearby": trajectory(4.0, [0.0, -5.0, 2.0]),
        }
    )
    [metric] = MinDistanceToObstacleScorer(default_eval_config).calculate(
        SimpleNamespace(timestamps_us=timestamps, actor_polygons=polygons)
    )

    # The nearby box first overlaps ego in height, then clears it, then touches it.
    assert metric.values == [2.0, float("inf"), 2.0]
    assert metric.valid == [True, False, True]
