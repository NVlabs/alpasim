# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""World-model metrics for the policy's sampled trajectory candidates, after the rollout."""

from dataclasses import dataclass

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
from eval.scorers.base import Scorer
from eval.scorers.ground_truth import _end_direction, lateral_distances_to_gt
from eval.scorers.offroad import _get_lane_polygon, _is_offroad


@dataclass(frozen=True)
class CandidateWorldScores:
    """World checks for the ``K`` plans of one decision over their ``H`` future waypoints.

    The per-plan arrays are ``(K, H)``: bool for the contact and off-road channels, float metres
    for ``lateral_dist_to_gt`` and ``progress``. ``valid`` is False for waypoints after the
    recording ends, which have no world state; their values stay 0. ``offroad_valid`` is True
    only where ``offroad`` was scored: a valid waypoint of a decision with a usable map.
    ``reference_progress`` and ``reference_valid`` are ``(H,)``: the recorded ego over the same
    waypoint times.
    """

    collision: np.ndarray
    collision_rear: np.ndarray
    # The contact is on the ego's front bumper or its side (the CLE's rule, eval/aggregation
    # ``collision_at_fault`` = front or lateral): the ego drove into the actor or alongside it. A
    # contact on the rear bumper alone is a logged actor driving into the slower plan, not at fault.
    collision_at_fault: np.ndarray
    offroad: np.ndarray
    # ``GroundTruthScorer``'s ``lateral_dist_to_gt_trajectory`` of the planned box centre: the
    # scene score fails a drive (``left_corridor_laterally``) once it reaches the corridor width.
    lateral_dist_to_gt: np.ndarray
    # Arc length along the recorded path, as ``GroundTruthScorer``'s ``progress`` measures it
    # (projection of the box centre onto the full recorded path), from the executed ego's
    # projection at the decision to the planned box centre's.
    progress: np.ndarray
    valid: np.ndarray
    offroad_valid: np.ndarray
    # The recorded ego's progress over the same waypoint times, from its own pose at the decision.
    reference_progress: np.ndarray
    reference_valid: np.ndarray


class CandidateWorldScorer:
    """Score sampled plans against the logged actors and the map, one decision at a time.

    ``CandidateTrajectoryScorer`` applies it to every logged decision; callers outside the eval
    service (for example a training loop labelling plans it samples itself) can apply the same
    verdicts to their own plans. Work that repeats across poses is done once: each plan is
    interpolated once for its whole horizon, the logged actor boxes are tabulated once on the
    simulation's timestamp grid (a waypoint reads the nearest grid entry, at most half a step
    away) and queried through a spatial index, and lane polygons and lane unions are cached across
    decisions.

    Off-road scores each decision's plans against the map its ``map_source`` gives for the ego
    pose at that decision (``eval.map_source``). A decision without a map with lanes or road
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
    ) -> None:
        """Bind the world state every decision is scored against.

        Args:
            other_trajectories: Logged actors other than the ego, poses local->aabb.
            actor_timestamps_us: The simulation's timestamp grid the actor boxes are tabulated on.
            last_recorded_timestamp_us: Waypoints after it have no world state and stay invalid.
            map_source: The map each decision is scored against (``map_source_for``); None
                for clips without a map. An online source carries snapshot continuity, so it
                must belong to this scorer alone, and decisions must be scored in time order.
            recorded_ego: The recorded ego drive, poses local->aabb; the corridor and progress
                channels measure against its path.
            offroad_cushion_m: Off-road label cushion: a planned footprint closer than this to
                the road edge is off-road. 0 disables it.
            offroad_cushion_ramp_s: The cushion grows linearly from 0 at the decision to its full
                value this many seconds ahead, so a plan that keeps hugging the edge is off-road
                within the first second while a plan that steers away from an edge it already
                hugs stays feasible.
        """
        if offroad_cushion_ramp_s <= 0.0:
            raise ValueError("offroad_cushion_ramp_s must be positive")
        self._offroad_cushion_m = offroad_cushion_m
        self._offroad_cushion_ramp_s = offroad_cushion_ramp_s
        self._last_recorded_timestamp_us = last_recorded_timestamp_us
        self._map_source = map_source
        self._recorded_ego = recorded_ego
        self._recorded_path = recorded_ego.to_linestring()
        self._recorded_end_direction = _end_direction(self._recorded_path)
        # Logged actor boxes on the timestamp grid, in actor order; one interpolation per actor.
        self._actor_timestamps_us = np.unique(
            np.asarray(actor_timestamps_us, dtype=np.int64)
        )
        if len(self._actor_timestamps_us) == 0:
            raise ValueError("actor timestamps must not be empty")
        self._actor_boxes: list[list[ExtrudedPolygon]] = [
            [] for _ in self._actor_timestamps_us
        ]
        for trajectory in other_trajectories:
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
        self._actor_trees: dict[int, shapely.STRtree | None] = {}
        self._lane_polygons: dict[int, BaseGeometry] = {}
        self._lane_unions: dict[tuple[int, ...], BaseGeometry | None] = {}

    @property
    def scores_offroad(self) -> bool:
        """Whether any map is available, so the offroad channel carries a verdict."""
        return self._map_source is not None

    def _decision_map(
        self, now_time_us: int, ego_pose_local_aabb: geometry.Pose
    ) -> VectorMap | None:
        """Return the vector map for one decision; None without lanes or road edges."""
        if self._map_source is None:
            return None
        vector_map = self._map_source.map_at(int(now_time_us), ego_pose_local_aabb)
        if vector_map is None or not (vector_map.lanes or vector_map.road_edges):
            return None
        return vector_map

    def _actors(
        self, timestamp_us: int
    ) -> tuple[shapely.STRtree | None, list[ExtrudedPolygon]]:
        """Logged actor boxes at the grid timestamp nearest to ``timestamp_us``."""
        grid = self._actor_timestamps_us
        index = int(np.searchsorted(grid, timestamp_us))
        if index == len(grid) or (
            index > 0 and timestamp_us - grid[index - 1] <= grid[index] - timestamp_us
        ):
            index -= 1
        boxes = self._actor_boxes[index]
        if index not in self._actor_trees:
            self._actor_trees[index] = (
                shapely.STRtree([box.footprint for box in boxes]) if boxes else None
            )
        return self._actor_trees[index], boxes

    def _lane_polygon(self, lane: vec_map_elements.RoadLane) -> BaseGeometry:
        polygon = self._lane_polygons.get(id(lane))
        if polygon is None:
            polygon = self._lane_polygons[id(lane)] = _get_lane_polygon(lane)
        return polygon

    def _lane_union(
        self, lanes: list[vec_map_elements.RoadLane]
    ) -> BaseGeometry | None:
        """Union of the lanes' polygons; None without lanes."""
        key = tuple(id(lane) for lane in lanes)
        if key not in self._lane_unions:
            self._lane_unions[key] = (
                shapely.ops.unary_union([self._lane_polygon(lane) for lane in lanes])
                if lanes
                else None
            )
        return self._lane_unions[key]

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
        cushions_m: np.ndarray | None = None,
    ) -> np.ndarray:
        """Off-road verdict for every pose of a decision.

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
        """The recorded ego's progress from its decision pose to each future waypoint time."""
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
        candidates: list[RenderableTrajectory],
    ) -> CandidateWorldScores:
        """Score one decision's plans.

        Args:
            now_time_us: The decision time; a plan's future waypoints are those after it.
            ego_pose_local_aabb: Executed ego pose local->aabb at the decision: the origin of the
                plans' progress and the pose that picks the online-map snapshot.
            candidates: The ``K`` sampled plans, poses local->aabb, all with the same horizon.

        Raises:
            ValueError: A plan has no future waypoint or the plans' horizons differ.
        """
        first_future = candidates[0].timestamps_us[
            candidates[0].timestamps_us > now_time_us
        ]
        horizon = len(first_future)
        if horizon == 0:
            raise ValueError("sampled trajectories must contain a future pose")
        shape = (len(candidates), horizon)
        collision_values = np.zeros(shape, dtype=bool)
        # Split by contact side as ``CollisionScorer`` does; a rear hit is a logged
        # (non-reactive) actor driving into the slower planned ego.
        collision_rear_values = np.zeros(shape, dtype=bool)
        collision_at_fault_values = np.zeros(shape, dtype=bool)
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
        vec_map = self._decision_map(now_time_us, ego_pose_local_aabb)
        # Poses the off-road pass scores after the collision pass: (candidate, waypoint) index,
        # x/y/z/yaw and footprint.
        offroad_cells: list[tuple[int, int]] = []
        offroad_xyzh: list[np.ndarray] = []
        offroad_polygons: list[shapely.Polygon] = []
        offroad_cushions: list[float] = []

        for candidate_index, candidate in enumerate(candidates):
            future_timestamps = candidate.timestamps_us[
                candidate.timestamps_us > now_time_us
            ]
            if len(future_timestamps) != horizon:
                raise ValueError("sampled trajectory horizon must be constant")
            # Waypoints after the recording ends have no world state and stay invalid.
            scored_timestamps = future_timestamps[
                future_timestamps <= self._last_recorded_timestamp_us
            ]
            if len(scored_timestamps) == 0:
                continue
            plan = candidate.interpolate_to_timestamps(scored_timestamps)
            ego_boxes = plan.to_extruded_polygons()
            front_bumpers = plan.to_front_bumper_lines()
            rear_bumpers = plan.to_rear_bumper_lines()
            ego_positions = plan.positions
            ego_yaws = plan.yaws
            scored = len(scored_timestamps)
            lateral_dist_values[candidate_index, :scored] = lateral_distances_to_gt(
                self._recorded_path,
                ego_positions[:, :2],
                self._recorded_end_direction,
            )
            progress_values[candidate_index, :scored] = (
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
                valid[candidate_index, horizon_index] = True
                ego_box = ego_boxes[horizon_index]

                # Every actor whose box touches the planned ego box; categories accumulate
                # across actors as in ``CollisionScorer``.
                tree, actor_boxes = self._actors(timestamp_us)
                hits = tree.query(ego_box.footprint) if tree is not None else []
                for hit in hits:
                    other_box = actor_boxes[int(hit)]
                    if not ego_box.intersects(other_box):
                        continue
                    other_polygon = other_box.footprint
                    collision_values[candidate_index, horizon_index] = True
                    if front_bumpers[horizon_index].intersects(
                        other_polygon
                    ) or not rear_bumpers[horizon_index].intersects(other_polygon):
                        collision_at_fault_values[candidate_index, horizon_index] = True
                    else:
                        collision_rear_values[candidate_index, horizon_index] = True

                if vec_map is None:
                    continue
                offroad_cells.append((candidate_index, horizon_index))
                offroad_xyzh.append(
                    np.array([*ego_positions[horizon_index], ego_yaws[horizon_index]])
                )
                offroad_polygons.append(ego_box.footprint)
                offroad_cushions.append(float(offroad_cushion[horizon_index]))
        if offroad_cells:
            offroad = self._offroad(
                vec_map,
                np.asarray(offroad_xyzh),
                offroad_polygons,
                np.asarray(offroad_cushions),
            )
            rows, columns = zip(*offroad_cells, strict=True)
            offroad_values[list(rows), list(columns)] = offroad
            offroad_valid[list(rows), list(columns)] = True
        return CandidateWorldScores(
            collision=collision_values,
            collision_rear=collision_rear_values,
            collision_at_fault=collision_at_fault_values,
            offroad=offroad_values,
            lateral_dist_to_gt=lateral_dist_values,
            progress=progress_values,
            valid=valid,
            offroad_valid=offroad_valid,
            reference_progress=reference_progress,
            reference_valid=reference_valid,
        )


class CandidateTrajectoryScorer(Scorer):
    """Score every sampled trajectory after the closed-loop rollout finishes.

    Enabled by ``eval.candidate_trajectories.enabled``. For every decision with
    ``DriveResponse.debug_info.sampled_trajectories`` it reports, per plan ``k`` and future
    waypoint ``h``, the dense series ``candidate/<channel>/k=<k>/h=<h>`` with the channels
    ``collision``, ``collision_rear``, ``collision_at_fault``, ``lateral_dist_to_gt``,
    ``progress`` and, when the rollout has a map source, ``offroad``; and per waypoint the recorded
    ego's ``candidate/reference_progress/h=<h>``. Values are ordered by policy decision
    timestamp, so the runtime response preserves the logical ``(T, K, H)`` tensor without a
    second evaluation RPC or simulator rollout. Off-road uses the map source the executed-drive
    ``OffRoadScorer`` uses: the rollout's online map when it has one, else the static map.
    ``offroad`` is valid only where that map was usable at the decision. The per-decision work
    is ``CandidateWorldScorer``.

    ``ScenarioEvaluator`` keeps these series out of the aggregated metrics and
    ``metrics.parquet``; only the rollout return carries them.
    """

    def calculate(self, simulation_result: SimulationResult) -> list[MetricReturn]:
        """Calculate the candidate channels for every decision with sampled trajectories."""
        candidate_cfg = self.cfg.candidate_trajectories
        if not candidate_cfg.enabled:
            return []
        responses = [
            response
            for response in simulation_result.driver_responses.per_timestep_driver_responses
            if response.sampled_trajectories
        ]
        if not responses:
            return []

        num_candidates = len(responses[0].sampled_trajectories)
        scorer = CandidateWorldScorer(
            other_trajectories=[
                trajectory
                for agent_id, trajectory in simulation_result.actor_trajectories.items()
                if agent_id != "EGO"
            ],
            actor_timestamps_us=simulation_result.timestamps_us,
            last_recorded_timestamp_us=int(simulation_result.timestamps_us[-1]),
            map_source=map_source_for(simulation_result, self.cfg.online_map),
            recorded_ego=simulation_result.ego_recorded_ground_truth_trajectory,
            offroad_cushion_m=candidate_cfg.offroad_cushion_m,
            offroad_cushion_ramp_s=candidate_cfg.offroad_cushion_ramp_s,
        )
        ego_trajectory = simulation_result.actor_trajectories["EGO"]
        ego_poses = ego_trajectory.interpolate_poses_list(
            np.asarray(
                [response.now_time_us for response in responses], dtype=np.uint64
            )
        )

        decisions: list[CandidateWorldScores] = []
        for response, ego_pose in zip(responses, ego_poses, strict=True):
            if len(response.sampled_trajectories) != num_candidates:
                raise ValueError(
                    "sampled trajectory count must be constant across decisions"
                )
            scores = scorer.score(
                int(response.now_time_us), ego_pose, response.sampled_trajectories
            )
            if decisions and scores.valid.shape != decisions[0].valid.shape:
                raise ValueError("sampled trajectory horizon must be constant")
            decisions.append(scores)

        timestamps_us = [response.now_time_us for response in responses]
        horizon = decisions[0].valid.shape[1]
        # Channel name -> validity field of ``CandidateWorldScores``.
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
                np.stack([getattr(scores, name) for scores in decisions]),
                np.stack([getattr(scores, valid_name) for scores in decisions]),
            )
            for name, valid_name in channel_validity.items()
        ]
        metrics: list[MetricReturn] = []
        for candidate_index in range(num_candidates):
            for horizon_index in range(horizon):
                for metric_name, values, valid in channels:
                    metrics.append(
                        MetricReturn(
                            name=(
                                f"candidate/{metric_name}/k={candidate_index}/h={horizon_index}"
                            ),
                            timestamps_us=timestamps_us,
                            values=values[:, candidate_index, horizon_index].tolist(),
                            valid=valid[:, candidate_index, horizon_index].tolist(),
                            time_aggregation=AggregationType.MEAN,
                        )
                    )
        reference = np.stack([scores.reference_progress for scores in decisions])
        reference_valid = np.stack([scores.reference_valid for scores in decisions])
        for horizon_index in range(horizon):
            metrics.append(
                MetricReturn(
                    name=f"candidate/reference_progress/h={horizon_index}",
                    timestamps_us=timestamps_us,
                    values=reference[:, horizon_index].tolist(),
                    valid=reference_valid[:, horizon_index].tolist(),
                    time_aggregation=AggregationType.MEAN,
                )
            )
        return metrics
