# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from eval.data import AggregationType, MetricReturn, SimulationResult
from eval.scorers.base import Scorer

_NO_ELIGIBLE_ACTORS_SENTINEL = float("inf")


class MinDistanceToObstacleScorer(Scorer):
    """Computes minimum horizontal clearance to actors at ego height.

    Metric name: ``min_distance_to_obstacle_m``

    An actor is eligible when its box overlaps or touches the ego box in
    height. The metric takes the minimum footprint distance over eligible
    actors and aggregates with MIN over valid timesteps. Timesteps without an
    eligible actor are invalid.
    """

    def calculate(self, simulation_result: SimulationResult) -> list[MetricReturn]:
        distances: list[float] = []
        valids: list[bool] = []

        for ts in simulation_result.timestamps_us:
            timestep_polygons = simulation_result.actor_polygons.get_polygons_at_time(
                ts
            )
            ego_idx = timestep_polygons.get_idx_for_agent("EGO")
            ego_box = timestep_polygons.boxes[ego_idx]
            min_dist = min(
                (
                    ego_box.footprint.distance(box.footprint)
                    for i, box in enumerate(timestep_polygons.boxes)
                    if i != ego_idx and ego_box.overlaps_height(box)
                ),
                default=None,
            )
            distances.append(
                _NO_ELIGIBLE_ACTORS_SENTINEL if min_dist is None else min_dist
            )
            valids.append(min_dist is not None)

        return [
            MetricReturn(
                name="min_distance_to_obstacle_m",
                values=distances,
                valid=valids,
                timestamps_us=list(simulation_result.timestamps_us),
                time_aggregation=AggregationType.MIN,
            )
        ]
