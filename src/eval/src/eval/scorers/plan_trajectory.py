# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""World-model metrics for the policy's sampled plans, after the rollout."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import shapely
import shapely.ops
from alpasim_utils import geometry
from shapely.geometry.base import BaseGeometry
from trajdata.maps import VectorMap, vec_map_elements

from eval.data import (
    AggregationType,
    ExtrudedPolygon,
    MetricReturn,
    RenderableTrajectory,
    SimulationResult,
)
from eval.map_source import MapSource, map_source_for
from eval.scenario_rules.core import Thresholds
from eval.scenario_rules.regions import Region
from eval.scorers.base import Scorer
from eval.scorers.ground_truth import _end_direction, lateral_distances_to_gt
from eval.scorers.offroad import _get_lane_polygon, _is_offroad, _load_map_regions


@dataclass(frozen=True)
class PlanWorldScores:
    """World checks for the ``K`` plans of one tick over their ``H`` future waypoints.

    The per-plan arrays are ``(K, H)``: bool for the contact and off-road channels, float metres
    for ``lateral_dist_to_gt`` and ``progress``. ``valid`` is False for waypoints after the
    recording ends, which have no world state; their values stay 0. ``offroad_valid`` is True
    only where ``offroad`` was scored: a valid waypoint of a tick with a usable map.
    ``reference_progress`` and ``reference_valid`` are ``(H,)``: the recorded ego over the same
    waypoint times.
    """

    collision: np.ndarray
    collision_rear: np.ndarray
    # The contact is on the ego's front bumper or its side (the CLE's rule, eval/aggregation
    # ``collision_at_fault`` = front or lateral): the ego drove into the actor or alongside it. A
    # contact on the rear bumper alone is a logged actor driving into the slower plan, not at fault.
    collision_at_fault: np.ndarray
    # The lowest actor index among the actors in an at-fault contact, with actors numbered as
    # ``PlanWorldScorer.actors_at`` numbers them; -1 where there is none.
    at_fault_actor: np.ndarray
    offroad: np.ndarray
    # ``GroundTruthScorer``'s ``lateral_dist_to_gt_trajectory`` of the planned box centre: the
    # scene score fails a drive (``left_corridor_laterally``) once it reaches the corridor width.
    lateral_dist_to_gt: np.ndarray
    # Arc length along the recorded path, as ``GroundTruthScorer``'s ``progress`` measures it
    # (projection of the box centre onto the full recorded path), from the executed ego's
    # projection at the tick to the planned box centre's.
    progress: np.ndarray
    valid: np.ndarray
    offroad_valid: np.ndarray
    # The recorded ego's progress over the same waypoint times, from its own pose at the tick.
    reference_progress: np.ndarray
    reference_valid: np.ndarray
    # The online-map snapshot the tick's plans were scored on; None for a static map, no
    # map, or no snapshot covering the ego.
    map_snapshot_timestamp_us: int | None


def usable_map(vector_map: VectorMap | None) -> VectorMap | None:
    """Return the map when it has lanes or road edges, the off-road rule's inputs; else None."""
    if vector_map is None or not (vector_map.lanes or vector_map.road_edges):
        return None
    return vector_map


class PlanWorldScorer:
    """Score sampled plans against the logged actors and the map, one tick at a time.

    ``PlanTrajectoryScorer`` applies it to every logged tick; callers outside the eval
    service (for example a training loop labelling plans it samples itself) can apply the same
    verdicts to their own plans. Work that repeats across poses is done once: each plan is
    interpolated once for its whole horizon, the logged actor boxes are tabulated once on the
    simulation's timestamp grid (a waypoint reads the nearest grid entry, at most half a step
    away) and queried through a spatial index, and lane polygons and lane unions are cached across
    ticks.

    Off-road scores each tick's plans against the map its ``map_source`` gives for the ego
    pose at that tick (``eval.map_source``). A tick without a map with lanes or road
    edges (no snapshot covering the ego, or an empty map) leaves its offroad cells invalid in
    ``offroad_valid``. Without a map source, ``scores_offroad`` is False.
    """

    def __init__(
        self,
        other_trajectories: list[RenderableTrajectory],
        actor_timestamps_us: np.ndarray,
        last_recorded_timestamp_us: int,
        map_source: MapSource | None,
        recorded_ego: RenderableTrajectory,
        offroad_cushion_m: float = 0.0,
        offroad_cushion_ramp_s: float = 1.0,
        drivable_areas: Sequence[Region] = (),
        elevation_tolerance_m: float = Thresholds().max_elevation_delta_m,
    ) -> None:
        """Bind the world state every tick is scored against.

        Args:
            other_trajectories: Logged actors other than the ego, poses local->aabb.
            actor_timestamps_us: The simulation's timestamp grid the actor boxes are tabulated on.
            last_recorded_timestamp_us: Waypoints after it have no world state and stay invalid.
            map_source: The map each tick is scored against (``map_source_for``); None
                for clips without a map. An online source carries snapshot continuity, so it
                must belong to this scorer alone, and ticks must be scored in time order.
            recorded_ego: The recorded ego drive, poses local->aabb; the corridor and progress
                channels measure against its path.
            offroad_cushion_m: Off-road label cushion: a planned footprint closer than this to
                the road edge is off-road. 0 disables it.
            offroad_cushion_ramp_s: The cushion grows linearly from 0 at the tick to its full
                value this many seconds ahead, so a plan that keeps hugging the edge is off-road
                within the first second while a plan that steers away from an edge it already
                hugs stays feasible.
            drivable_areas: Reviewed drivable polygons for this scene.
            elevation_tolerance_m: Maximum height difference for a drivable area to apply.
        """
        if offroad_cushion_ramp_s <= 0.0:
            raise ValueError("offroad_cushion_ramp_s must be positive")
        self._drivable_areas = drivable_areas
        self._elevation_tolerance_m = elevation_tolerance_m
        self._offroad_cushion_m = offroad_cushion_m
        self._offroad_cushion_ramp_s = offroad_cushion_ramp_s
        self._last_recorded_timestamp_us = last_recorded_timestamp_us
        self._map_source = map_source
        self._recorded_ego = recorded_ego
        self._recorded_path = recorded_ego.to_linestring()
        self._recorded_end_direction = _end_direction(self._recorded_path)
        # Logged actor boxes on the timestamp grid, in actor order, with each box's index in
        # ``other_trajectories``; one interpolation per actor.
        self._actor_timestamps_us = np.unique(
            np.asarray(actor_timestamps_us, dtype=np.int64)
        )
        if len(self._actor_timestamps_us) == 0:
            raise ValueError("actor timestamps must not be empty")
        self._actor_boxes: list[list[ExtrudedPolygon]] = [
            [] for _ in self._actor_timestamps_us
        ]
        self._actor_indices: list[list[int]] = [[] for _ in self._actor_timestamps_us]
        for actor_index, trajectory in enumerate(other_trajectories):
            time_range = trajectory.time_range_us
            covered = [
                index
                for index, timestamp_us in enumerate(self._actor_timestamps_us.tolist())
                if timestamp_us in time_range
            ]
            if not covered:
                continue
            boxes = trajectory.interpolate_to_timestamps(
                self._actor_timestamps_us[covered].astype(np.uint64)
            ).to_extruded_polygons()
            for index, box in zip(covered, boxes, strict=True):
                self._actor_boxes[index].append(box)
                self._actor_indices[index].append(actor_index)
        self._actor_trees: dict[int, shapely.STRtree | None] = {}
        self._lane_polygons: dict[int, BaseGeometry] = {}
        self._lane_unions: dict[tuple[int, ...], BaseGeometry | None] = {}

    @property
    def scores_offroad(self) -> bool:
        """Whether any map is available, so the offroad channel carries a verdict."""
        return self._map_source is not None

    def _grid_index(self, timestamp_us: int) -> int:
        """Index of the grid timestamp nearest to ``timestamp_us``; the earlier one on a tie."""
        grid = self._actor_timestamps_us
        index = int(np.searchsorted(grid, timestamp_us))
        if index == len(grid) or (
            index > 0 and timestamp_us - grid[index - 1] <= grid[index] - timestamp_us
        ):
            index -= 1
        return index

    def actors_at(self, timestamp_us: int) -> tuple[list[int], list[shapely.Polygon]]:
        """Logged actors at the grid timestamp nearest to ``timestamp_us``.

        Returns each actor's index and its box footprint. An actor's index is its position in
        the actor list the scorer was built with (``other_trajectories``).
        """
        index = self._grid_index(timestamp_us)
        return list(self._actor_indices[index]), [
            box.footprint for box in self._actor_boxes[index]
        ]

    def _actors(
        self, timestamp_us: int
    ) -> tuple[shapely.STRtree | None, list[ExtrudedPolygon], list[int]]:
        """Logged actor boxes at the grid timestamp nearest to ``timestamp_us``.

        Returns their footprint index, the boxes and each box's index in ``other_trajectories``.
        """
        index = self._grid_index(timestamp_us)
        boxes = self._actor_boxes[index]
        if index not in self._actor_trees:
            self._actor_trees[index] = (
                shapely.STRtree([box.footprint for box in boxes]) if boxes else None
            )
        return self._actor_trees[index], boxes, self._actor_indices[index]

    def _lane_polygon(self, lane: vec_map_elements.RoadLane) -> BaseGeometry:
        polygon = self._lane_polygons.get(id(lane))
        if polygon is None:
            polygon = self._lane_polygons[id(lane)] = _get_lane_polygon(lane)
        return polygon

    def _lane_union(
        self, lanes: list[vec_map_elements.RoadLane]
    ) -> BaseGeometry | None:
        """Union of the lanes' polygons; None without lanes."""
        key = tuple(sorted(id(lane) for lane in lanes))
        if key not in self._lane_unions:
            self._lane_unions[key] = (
                shapely.ops.unary_union([self._lane_polygon(lane) for lane in lanes])
                if lanes
                else None
            )
        return self._lane_unions[key]

    def lane_union_near(
        self, vec_map: VectorMap, xyz: np.ndarray
    ) -> BaseGeometry | None:
        """Union of the lanes with a centre point within 6 m of any of the ``(N, 3)`` points.

        These are the lanes the off-road rule tests a footprint at those points against; None
        without lanes. Passed maps must remain alive for the scorer's lifetime because lane
        polygons and unions are cached by lane object identity.
        """
        lanes = {
            id(lane): lane
            for group in self._possible_lanes(vec_map, xyz)
            for lane in group
        }
        return self._lane_union(list(lanes.values())) if lanes else None

    @staticmethod
    def _possible_lanes(
        vec_map, xyz: np.ndarray
    ) -> list[list[vec_map_elements.RoadLane]]:
        """Lanes with a centre point within 6 m of each pose, for all poses in one query.

        The same lane set ``VectorMap.get_current_lane(max_dist=6, max_heading_error=2 * pi)``
        returns per pose (a wrapped heading error never reaches 2 pi); a map without lanes has none.
        """
        lane_tree = vec_map.search_kdtrees.get(
            vec_map_elements.MapElementType.ROAD_LANE
        )
        if lane_tree is None:
            return [[] for _ in xyz]
        return [
            (
                [
                    vec_map.lanes[lane_index]
                    for lane_index in np.unique(
                        lane_tree.polyline_inds[np.asarray(points, dtype=int)]
                    )
                ]
                if len(points)
                else []
            )
            for points in lane_tree.kdtree.query_ball_point(xyz, 6)
        ]

    def _offroad(
        self,
        vec_map,
        ego_xyzh: np.ndarray,
        ego_polygons: list[shapely.Polygon],
        timestamps_us: list[int],
        cushions_m: np.ndarray | None = None,
    ) -> np.ndarray:
        """Off-road verdict for every pose of a tick.

        Lane lookup and the lane-contains test run over all poses at once; poses whose footprint,
        grown by that pose's label cushion, a lane polygon contains are on-road, the rest go
        through ``_is_offroad`` one by one.
        """
        possible_lanes = self._possible_lanes(vec_map, ego_xyzh[:, :3])
        polygon_array = np.asarray(ego_polygons, dtype=object)
        if cushions_m is not None:
            polygon_array = np.asarray(
                [
                    polygon.buffer(float(cushion)) if cushion > 0.0 else polygon
                    for polygon, cushion in zip(ego_polygons, cushions_m)
                ],
                dtype=object,
            )
        poses_by_lane: dict[int, list[int]] = {}
        for pose_index, lanes in enumerate(possible_lanes):
            for lane in lanes:
                poses_by_lane.setdefault(id(lane), []).append(pose_index)
        contains: dict[tuple[int, int], bool] = {}
        for lanes in possible_lanes:
            for lane in lanes:
                pose_indices = poses_by_lane.pop(id(lane), None)
                if pose_indices is None:
                    continue
                inside = shapely.contains(
                    self._lane_polygon(lane), polygon_array[pose_indices]
                )
                contains.update(
                    zip(((id(lane), i) for i in pose_indices), inside.tolist())
                )
        offroad = np.zeros(len(ego_polygons), dtype=bool)
        for pose_index, lanes in enumerate(possible_lanes):
            if any(contains[(id(lane), pose_index)] for lane in lanes):
                continue
            offroad[pose_index] = _is_offroad(
                vec_map,
                ego_xyzh[pose_index],
                ego_polygons[pose_index],
                possible_lanes=lanes,
                current_lanes_containing_polygon=[],
                lane_union=self._lane_union(lanes),
                drivable_areas=self._drivable_areas,
                timestamp_us=timestamps_us[pose_index],
                elevation_tolerance_m=self._elevation_tolerance_m,
                cushion_m=(
                    float(cushions_m[pose_index]) if cushions_m is not None else 0.0
                ),
            )
        return offroad

    def _recorded_progress(self, xy: np.ndarray) -> np.ndarray:
        """Arc length along the recorded path to the projection of each ``(N, 2)`` point."""
        return shapely.line_locate_point(
            self._recorded_path, shapely.points(np.asarray(xy, dtype=np.float64))
        )

    def _reference_progress(
        self, now_time_us: int, future_timestamps: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The recorded ego's progress from its tick pose to each future waypoint time."""
        progress = np.zeros(len(future_timestamps), dtype=np.float64)
        time_range = self._recorded_ego.time_range_us
        covered = np.asarray(
            [
                now_time_us in time_range
                and int(timestamp_us) in time_range
                and timestamp_us <= self._last_recorded_timestamp_us
                for timestamp_us in future_timestamps
            ],
            dtype=bool,
        )
        if covered.any():
            timestamps = np.concatenate(
                [[now_time_us], future_timestamps[covered]]
            ).astype(np.uint64)
            located = self._recorded_progress(
                self._recorded_ego.interpolate_to_timestamps(timestamps).positions[
                    :, :2
                ]
            )
            progress[covered] = located[1:] - located[0]
        return progress, covered

    def score(
        self,
        now_time_us: int,
        ego_pose_local_aabb: geometry.Pose,
        plans: list[RenderableTrajectory],
    ) -> PlanWorldScores:
        """Score one tick's plans on the map the map source selects for it.

        Args:
            now_time_us: The tick time; a plan's future waypoints are those after it.
            ego_pose_local_aabb: Executed ego pose local->aabb at the tick: the origin of the
                plans' progress and the pose that picks the online-map snapshot.
            plans: The ``K`` sampled plans, poses local->aabb, all with the same horizon.

        Raises:
            ValueError: A plan has no future waypoint or the plans' horizons differ.
        """
        if self._map_source is None:
            return self.score_on_map(now_time_us, ego_pose_local_aabb, plans, None)
        vec_map = usable_map(
            self._map_source.map_at(int(now_time_us), ego_pose_local_aabb)
        )
        scores = self.score_on_map(now_time_us, ego_pose_local_aabb, plans, vec_map)
        return replace(
            scores,
            map_snapshot_timestamp_us=(
                self._map_source.snapshot_timestamp_us if vec_map is not None else None
            ),
        )

    def score_on_map(
        self,
        now_time_us: int,
        ego_pose_local_aabb: geometry.Pose,
        plans: list[RenderableTrajectory],
        vec_map: VectorMap | None,
    ) -> PlanWorldScores:
        """Score one tick's plans on a given map, as ``score`` does on the selected one.

        None or a map without lanes or road edges (``usable_map``) leaves off-road unscored.
        The scores carry no ``map_snapshot_timestamp_us``. Passed maps must remain alive for the
        scorer's lifetime because lane polygons and unions are cached by lane object identity. A
        caller that re-scores plans of a tick ``score`` already scored, on that tick's
        snapshot, uses this.
        """
        vec_map = usable_map(vec_map)
        first_future = plans[0].timestamps_us[plans[0].timestamps_us > now_time_us]
        horizon = len(first_future)
        if horizon == 0:
            raise ValueError("sampled trajectories must contain a future pose")
        shape = (len(plans), horizon)
        collision_values = np.zeros(shape, dtype=bool)
        # Split by contact side as ``CollisionScorer`` does; a rear hit is a logged
        # (non-reactive) actor driving into the slower planned ego.
        collision_rear_values = np.zeros(shape, dtype=bool)
        collision_at_fault_values = np.zeros(shape, dtype=bool)
        at_fault_actor = np.full(shape, -1, dtype=np.int64)
        offroad_values = np.zeros(shape, dtype=bool)
        offroad_valid = np.zeros(shape, dtype=bool)
        lateral_dist_values = np.zeros(shape, dtype=np.float64)
        progress_values = np.zeros(shape, dtype=np.float64)
        valid = np.zeros(shape, dtype=bool)
        progress_origin = self._recorded_progress(
            np.asarray(ego_pose_local_aabb.vec3, dtype=np.float64)[None, :2]
        )[0]
        reference_progress, reference_valid = self._reference_progress(
            now_time_us, first_future
        )
        # Poses the off-road pass scores after the collision pass: (plan, waypoint) index,
        # x/y/z/yaw and footprint.
        offroad_cells: list[tuple[int, int]] = []
        offroad_xyzh: list[np.ndarray] = []
        offroad_polygons: list[shapely.Polygon] = []
        offroad_cushions: list[float] = []
        offroad_times: list[int] = []

        for plan_index, sampled_plan in enumerate(plans):
            future_timestamps = sampled_plan.timestamps_us[
                sampled_plan.timestamps_us > now_time_us
            ]
            if len(future_timestamps) != horizon:
                raise ValueError("sampled trajectory horizon must be constant")
            # Waypoints after the recording ends have no world state and stay invalid.
            scored_timestamps = future_timestamps[
                future_timestamps <= self._last_recorded_timestamp_us
            ]
            if len(scored_timestamps) == 0:
                continue
            plan = sampled_plan.interpolate_to_timestamps(scored_timestamps)
            ego_boxes = plan.to_extruded_polygons()
            front_bumpers = plan.to_front_bumper_lines()
            rear_bumpers = plan.to_rear_bumper_lines()
            ego_positions = plan.positions
            ego_yaws = plan.yaws
            scored = len(scored_timestamps)
            lateral_dist_values[plan_index, :scored] = lateral_distances_to_gt(
                self._recorded_path,
                ego_positions[:, :2],
                self._recorded_end_direction,
            )
            progress_values[plan_index, :scored] = (
                self._recorded_progress(ego_positions[:, :2]) - progress_origin
            )
            seconds_ahead = (
                scored_timestamps.astype(np.float64) - float(now_time_us)
            ) / 1e6
            offroad_cushion = self._offroad_cushion_m * np.clip(
                seconds_ahead / self._offroad_cushion_ramp_s, 0.0, 1.0
            )
            for horizon_index, timestamp_us in enumerate(scored_timestamps):
                timestamp_us = int(timestamp_us)
                valid[plan_index, horizon_index] = True
                ego_box = ego_boxes[horizon_index]

                # Every actor whose box touches the planned ego box; categories accumulate
                # across actors as in ``CollisionScorer``.
                tree, actor_boxes, actor_indices = self._actors(timestamp_us)
                hits = tree.query(ego_box.footprint) if tree is not None else []
                for hit in hits:
                    other_box = actor_boxes[int(hit)]
                    if not ego_box.intersects(other_box):
                        continue
                    other_polygon = other_box.footprint
                    collision_values[plan_index, horizon_index] = True
                    if front_bumpers[horizon_index].intersects(
                        other_polygon
                    ) or not rear_bumpers[horizon_index].intersects(other_polygon):
                        collision_at_fault_values[plan_index, horizon_index] = True
                        actor = actor_indices[int(hit)]
                        current = at_fault_actor[plan_index, horizon_index]
                        if current < 0 or actor < current:
                            at_fault_actor[plan_index, horizon_index] = actor
                    else:
                        collision_rear_values[plan_index, horizon_index] = True

                if vec_map is None:
                    continue
                offroad_cells.append((plan_index, horizon_index))
                offroad_xyzh.append(
                    np.array([*ego_positions[horizon_index], ego_yaws[horizon_index]])
                )
                offroad_polygons.append(ego_box.footprint)
                offroad_times.append(timestamp_us)
                offroad_cushions.append(float(offroad_cushion[horizon_index]))
        if offroad_cells:
            offroad = self._offroad(
                vec_map,
                np.asarray(offroad_xyzh),
                offroad_polygons,
                offroad_times,
                np.asarray(offroad_cushions),
            )
            rows, columns = zip(*offroad_cells, strict=True)
            offroad_values[list(rows), list(columns)] = offroad
            offroad_valid[list(rows), list(columns)] = True
        return PlanWorldScores(
            collision=collision_values,
            collision_rear=collision_rear_values,
            collision_at_fault=collision_at_fault_values,
            at_fault_actor=at_fault_actor,
            offroad=offroad_values,
            lateral_dist_to_gt=lateral_dist_values,
            progress=progress_values,
            valid=valid,
            offroad_valid=offroad_valid,
            reference_progress=reference_progress,
            reference_valid=reference_valid,
            map_snapshot_timestamp_us=None,
        )


class PlanTrajectoryScorer(Scorer):
    """Score every sampled trajectory after the closed-loop rollout finishes.

    Enabled by ``eval.plan_trajectories.enabled``. For every tick with
    ``DriveResponse.debug_info.sampled_trajectories`` it reports, per plan ``k`` and future
    waypoint ``h``, the dense series ``plan/<channel>/k=<k>/h=<h>`` with the channels
    ``collision``, ``collision_rear``, ``collision_at_fault``, ``lateral_dist_to_gt``,
    ``progress`` and, when the rollout has a map source, ``offroad``; and per waypoint the recorded
    ego's ``plan/reference_progress/h=<h>``. With a map source it also reports, per
    tick, ``plan/map_snapshot_timestamp_us``: the online-map snapshot the plans were
    scored on, valid only where one covered the ego (never with a static map). Values are ordered by policy tick
    timestamp, so the runtime response preserves the logical ``(T, K, H)`` tensor without a
    second evaluation RPC or simulator rollout. Off-road uses the map source the executed-drive
    ``OffRoadScorer`` uses: the rollout's online map when it has one, else the static map.
    ``offroad`` is valid only where that map was usable at the tick. The per-tick work
    is ``PlanWorldScorer``.

    ``ScenarioEvaluator`` keeps these series out of the aggregated metrics and
    ``metrics.parquet``; only the rollout return carries them.
    """

    def calculate(self, simulation_result: SimulationResult) -> list[MetricReturn]:
        """Calculate the plan channels for every tick with sampled trajectories."""
        plan_cfg = self.cfg.plan_trajectories
        if not plan_cfg.enabled:
            return []
        responses = [
            response
            for response in simulation_result.driver_responses.per_timestep_driver_responses
            if response.sampled_trajectories
        ]
        if not responses:
            return []

        num_plans = len(responses[0].sampled_trajectories)
        rules = self.cfg.scorers.scenario_rules
        regions = _load_map_regions(rules.annotations_path, simulation_result)
        scorer = PlanWorldScorer(
            other_trajectories=[
                trajectory
                for agent_id, trajectory in simulation_result.actor_trajectories.items()
                if agent_id != "EGO"
            ],
            actor_timestamps_us=simulation_result.timestamps_us,
            last_recorded_timestamp_us=int(simulation_result.timestamps_us[-1]),
            map_source=map_source_for(simulation_result, self.cfg.online_map),
            recorded_ego=simulation_result.ego_recorded_ground_truth_trajectory,
            offroad_cushion_m=plan_cfg.offroad_cushion_m,
            offroad_cushion_ramp_s=plan_cfg.offroad_cushion_ramp_s,
            drivable_areas=[r for r in regions if r.kind == "drivable_area"],
            elevation_tolerance_m=Thresholds(**rules.thresholds).max_elevation_delta_m,
        )
        ego_trajectory = simulation_result.actor_trajectories["EGO"]
        ego_poses = ego_trajectory.interpolate_poses_list(
            np.asarray(
                [response.now_time_us for response in responses], dtype=np.uint64
            )
        )

        ticks: list[PlanWorldScores] = []
        for response, ego_pose in zip(responses, ego_poses, strict=True):
            if len(response.sampled_trajectories) != num_plans:
                raise ValueError(
                    "sampled trajectory count must be constant across ticks"
                )
            scores = scorer.score(
                int(response.now_time_us), ego_pose, response.sampled_trajectories
            )
            if ticks and scores.valid.shape != ticks[0].valid.shape:
                raise ValueError("sampled trajectory horizon must be constant")
            ticks.append(scores)

        timestamps_us = [response.now_time_us for response in responses]
        horizon = ticks[0].valid.shape[1]
        # Channel name -> validity field of ``PlanWorldScores``.
        channel_validity = {
            "collision": "valid",
            "collision_rear": "valid",
            "collision_at_fault": "valid",
            "lateral_dist_to_gt": "valid",
            "progress": "valid",
        }
        if scorer.scores_offroad:
            channel_validity["offroad"] = "offroad_valid"
        channels = [
            (
                name,
                np.stack([getattr(scores, name) for scores in ticks]),
                np.stack([getattr(scores, valid_name) for scores in ticks]),
            )
            for name, valid_name in channel_validity.items()
        ]
        metrics: list[MetricReturn] = []
        for plan_index in range(num_plans):
            for horizon_index in range(horizon):
                for metric_name, values, valid in channels:
                    metrics.append(
                        MetricReturn(
                            name=(
                                f"plan/{metric_name}/k={plan_index}/h={horizon_index}"
                            ),
                            timestamps_us=timestamps_us,
                            values=values[:, plan_index, horizon_index].tolist(),
                            valid=valid[:, plan_index, horizon_index].tolist(),
                            time_aggregation=AggregationType.MEAN,
                        )
                    )
        if scorer.scores_offroad:
            snapshots = [scores.map_snapshot_timestamp_us for scores in ticks]
            metrics.append(
                MetricReturn(
                    name="plan/map_snapshot_timestamp_us",
                    timestamps_us=timestamps_us,
                    values=[
                        float(snapshot) if snapshot is not None else 0.0
                        for snapshot in snapshots
                    ],
                    valid=[snapshot is not None for snapshot in snapshots],
                    time_aggregation=AggregationType.LAST,
                )
            )
        reference = np.stack([scores.reference_progress for scores in ticks])
        reference_valid = np.stack([scores.reference_valid for scores in ticks])
        for horizon_index in range(horizon):
            metrics.append(
                MetricReturn(
                    name=f"plan/reference_progress/h={horizon_index}",
                    timestamps_us=timestamps_us,
                    values=reference[:, horizon_index].tolist(),
                    valid=reference_valid[:, horizon_index].tolist(),
                    time_aggregation=AggregationType.MEAN,
                )
            )
        return metrics
