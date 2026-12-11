# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Tests for post-rollout scoring of policy sampled plans."""

import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from conftest import create_test_eval_config
from scipy.spatial import cKDTree
from trajdata.maps import vec_map_elements

from eval.data import RAABB, ActorPolygons, DriverResponseAtTime, RenderableTrajectory
from eval.map_source import StaticMapSource
from eval.online_map import MapSelection, SelectionReason
from eval.scorers.plan_trajectory import (
    PlanTrajectoryScorer,
    PlanWorldScorer,
    usable_map,
)


def _cfg(**overrides):
    """Eval config with the plan scorer enabled."""
    cfg = create_test_eval_config()
    cfg.plan_trajectories.enabled = True
    for key, value in overrides.items():
        setattr(cfg.plan_trajectories, key, value)
    return cfg


def _trajectory(
    timestamps_us: list[int], xy: list[tuple[float, float]]
) -> RenderableTrajectory:
    return RenderableTrajectory(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        positions=np.asarray([[x, y, 0.0] for x, y in xy], dtype=np.float32),
        quaternions=np.asarray([[0.0, 0.0, 0.0, 1.0]] * len(xy), dtype=np.float32),
        raabb=RAABB(size_x=4.5, size_y=2.0, size_z=1.5, corner_radius_m=0.0),
    )


def _metric_by_name(metrics: list) -> dict:
    return {metric.name: metric for metric in metrics}


def _lane_index(lanes: list) -> SimpleNamespace:
    """A lane-centre KD-tree over the lanes' centre points, as trajdata builds it."""
    points = np.concatenate(
        [np.asarray(lane.center.points, dtype=float) for lane in lanes]
    )
    polyline_inds = np.concatenate(
        [np.full(len(lane.center.points), index) for index, lane in enumerate(lanes)]
    )
    return SimpleNamespace(kdtree=cKDTree(points), polyline_inds=polyline_inds)


def _straight_lane() -> SimpleNamespace:
    return SimpleNamespace(
        left_edge=None,
        center=SimpleNamespace(
            points=np.asarray([[x, 0.0, 0.0] for x in range(-100, 101, 2)], dtype=float)
        ),
    )


def test_scores_all_plans_and_waypoints_after_rollout() -> None:
    """Collision and offroad signals retain tick, plan, and horizon axes."""
    timestamps_us = [0, 100_000, 200_000]
    onroad = _trajectory(timestamps_us, [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    offroad = _trajectory(timestamps_us, [(0.0, 0.0), (10.0, 2.85), (20.0, 2.85)])
    response = DriverResponseAtTime(
        now_time_us=0,
        time_query_us=0,
        selected_trajectory=onroad,
        sampled_trajectories=[onroad, offroad],
    )
    warmup_response = DriverResponseAtTime(
        now_time_us=-100_000,
        time_query_us=-100_000,
        selected_trajectory=onroad,
        sampled_trajectories=[],
    )
    agent = _trajectory(timestamps_us, [(10.0, 0.0)] * 3)

    lane = _straight_lane()
    road_edge = SimpleNamespace(
        polyline=SimpleNamespace(
            points=np.asarray([[-100.0, 1.85, 0.0], [100.0, 1.85, 0.0]])
        )
    )
    vec_map = SimpleNamespace(
        lanes=[lane],
        search_kdtrees={
            vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane]),
            vec_map_elements.MapElementType.ROAD_EDGE: object(),
        },
        get_road_edges_within=lambda *_args, **_kwargs: [road_edge],
    )
    simulation_result = SimpleNamespace(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        actor_trajectories={"EGO": onroad, "agent": agent},
        driver_responses=SimpleNamespace(
            per_timestep_driver_responses=[warmup_response, response]
        ),
        vec_map=vec_map,
        online_map=None,
        ego_recorded_ground_truth_trajectory=onroad,
    )

    metrics = _metric_by_name(PlanTrajectoryScorer(_cfg()).calculate(simulation_result))

    assert metrics["plan/collision/k=0/h=0"].values == [True]
    assert metrics["plan/collision/k=0/h=1"].values == [False]
    assert metrics["plan/collision/k=1/h=0"].values == [False]
    # The stopped agent sits ahead of the plan at h=0: the ego drives into it.
    assert metrics["plan/collision_at_fault/k=0/h=0"].values == [True]
    assert metrics["plan/collision_at_fault/k=0/h=1"].values == [False]
    assert metrics["plan/offroad/k=0/h=0"].values == [False]
    assert metrics["plan/offroad/k=1/h=0"].values == [True]
    assert metrics["plan/offroad/k=1/h=1"].values == [True]
    assert all(metric.timestamps_us == [0] for metric in metrics.values())
    # A static map has no snapshot; every other series is valid.
    snapshot = metrics.pop("plan/map_snapshot_timestamp_us")
    assert snapshot.valid == [False]
    assert all(metric.valid == [True] for metric in metrics.values())


def test_marks_plan_waypoints_past_rollout_end_invalid() -> None:
    """Log-replay collision targets are invalid without a recorded future world state."""
    plan = _trajectory(
        [0, 100_000, 200_000],
        [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
    )
    response = DriverResponseAtTime(
        now_time_us=0,
        time_query_us=0,
        selected_trajectory=plan,
        sampled_trajectories=[plan],
    )
    vec_map = SimpleNamespace(
        lanes=[],
        road_edges=[],
        search_kdtrees={},
        get_road_edges_within=lambda *_args, **_kwargs: [],
    )
    simulation_result = SimpleNamespace(
        timestamps_us=np.asarray([0, 100_000], dtype=np.uint64),
        actor_trajectories={"EGO": plan},
        driver_responses=SimpleNamespace(per_timestep_driver_responses=[response]),
        vec_map=vec_map,
        online_map=None,
        ego_recorded_ground_truth_trajectory=plan,
    )

    metrics = _metric_by_name(PlanTrajectoryScorer(_cfg()).calculate(simulation_result))

    assert metrics["plan/collision/k=0/h=0"].valid == [True]
    assert metrics["plan/collision/k=0/h=1"].valid == [False]
    assert metrics["plan/offroad/k=0/h=1"].valid == [False]
    assert metrics["plan/lateral_dist_to_gt/k=0/h=1"].valid == [False]
    assert metrics["plan/reference_progress/h=1"].valid == [False]


def test_returns_no_plan_metrics_for_single_plan_driver() -> None:
    """Drivers that do not expose plan groups do not pay plan-scoring cost."""
    selected = _trajectory([0, 100_000], [(0.0, 0.0), (1.0, 0.0)])
    response = DriverResponseAtTime(
        now_time_us=0,
        time_query_us=0,
        selected_trajectory=selected,
        sampled_trajectories=[],
    )
    simulation_result = SimpleNamespace(
        driver_responses=SimpleNamespace(per_timestep_driver_responses=[response])
    )

    assert PlanTrajectoryScorer(_cfg()).calculate(simulation_result) == []


def test_rear_end_by_logged_actor_is_a_collision_but_not_at_fault() -> None:
    """A slower plan hit from behind by a logged actor is not the plan's fault."""
    timestamps_us = [0, 100_000, 200_000]
    braking = _trajectory(timestamps_us, [(0.0, 0.0), (1.0, 0.0), (1.5, 0.0)])
    follower = _trajectory(timestamps_us, [(-6.0, 0.0), (-3.0, 0.0), (1.0, 0.0)])
    response = DriverResponseAtTime(
        now_time_us=0,
        time_query_us=0,
        selected_trajectory=braking,
        sampled_trajectories=[braking, braking],
    )
    lane = _straight_lane()
    vec_map = SimpleNamespace(
        lanes=[lane],
        search_kdtrees={vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane])},
        get_road_edges_within=lambda *_args, **_kwargs: [],
    )
    simulation_result = SimpleNamespace(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        actor_trajectories={"EGO": braking, "follower": follower},
        driver_responses=SimpleNamespace(per_timestep_driver_responses=[response]),
        vec_map=vec_map,
        online_map=None,
        ego_recorded_ground_truth_trajectory=braking,
    )

    metrics = _metric_by_name(PlanTrajectoryScorer(_cfg()).calculate(simulation_result))

    assert metrics["plan/collision/k=0/h=1"].values == [True]
    assert metrics["plan/collision_rear/k=0/h=1"].values == [True]
    assert metrics["plan/collision_at_fault/k=0/h=1"].values == [False]


def test_side_contact_is_at_fault_whatever_the_speeds() -> None:
    """A plan overlapped on its side by a faster neighbour is at fault, as the CLE scores it
    (``collision_at_fault`` = front or lateral); only a rear-bumper contact is not."""
    timestamps_us = [0, 100_000, 200_000]
    plan = _trajectory(timestamps_us, [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])
    # A short box beside the plan at the first future waypoint, h=0 at 100 ms (x in [0, 2],
    # y in [0.5, 2.5]): it overlaps the 2 m wide ego box without touching the front (x=3.25) or
    # rear (x=-1.25) bumper line, at 40 m/s.
    neighbour = RenderableTrajectory(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        positions=np.asarray(
            [[-3.0, 1.5, 0.0], [1.0, 1.5, 0.0], [5.0, 1.5, 0.0]], dtype=np.float32
        ),
        quaternions=np.asarray([[0.0, 0.0, 0.0, 1.0]] * 3, dtype=np.float32),
        raabb=RAABB(size_x=2.0, size_y=2.0, size_z=1.5, corner_radius_m=0.0),
    )
    response = DriverResponseAtTime(
        now_time_us=0,
        time_query_us=0,
        selected_trajectory=plan,
        sampled_trajectories=[plan],
    )
    lane = _straight_lane()
    vec_map = SimpleNamespace(
        lanes=[lane],
        search_kdtrees={vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane])},
        get_road_edges_within=lambda *_args, **_kwargs: [],
    )
    simulation_result = SimpleNamespace(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        actor_trajectories={"EGO": plan, "neighbour": neighbour},
        driver_responses=SimpleNamespace(per_timestep_driver_responses=[response]),
        vec_map=vec_map,
        online_map=None,
        ego_recorded_ground_truth_trajectory=plan,
    )

    metrics = _metric_by_name(PlanTrajectoryScorer(_cfg()).calculate(simulation_result))

    assert metrics["plan/collision/k=0/h=0"].values == [True]
    assert metrics["plan/collision_rear/k=0/h=0"].values == [False]
    assert metrics["plan/collision_at_fault/k=0/h=0"].values == [True]


@pytest.mark.parametrize("front_actor_first", [True, False])
def test_front_and_rear_contacts_both_count_whatever_the_actor_order(
    front_actor_first: bool,
) -> None:
    """A plan touched on its front bumper by one actor and on its rear bumper by another is at
    fault and rear-ended, as ``CollisionScorer`` accumulates categories across actors.
    """
    timestamps_us = [0, 100_000, 200_000]
    # The plan at h=0 (100 ms) spans x in [-1.25, 3.25]; one actor overlaps each bumper line.
    plan = _trajectory(timestamps_us, [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])
    ahead = _trajectory(timestamps_us, [(5.0, 0.0)] * 3)
    behind = _trajectory(timestamps_us, [(-3.0, 0.0)] * 3)
    actors = [("ahead", ahead), ("behind", behind)]
    if not front_actor_first:
        actors.reverse()
    response = DriverResponseAtTime(
        now_time_us=0,
        time_query_us=0,
        selected_trajectory=plan,
        sampled_trajectories=[plan],
    )
    simulation_result = SimpleNamespace(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        actor_trajectories={"EGO": plan, **dict(actors)},
        driver_responses=SimpleNamespace(per_timestep_driver_responses=[response]),
        vec_map=None,
        online_map=None,
        ego_recorded_ground_truth_trajectory=plan,
    )

    metrics = _metric_by_name(PlanTrajectoryScorer(_cfg()).calculate(simulation_result))

    assert metrics["plan/collision/k=0/h=0"].values == [True]
    assert metrics["plan/collision_at_fault/k=0/h=0"].values == [True]
    assert metrics["plan/collision_rear/k=0/h=0"].values == [True]


@dataclass
class _Result:
    """The SimulationResult fields the plan scorer reads (a dataclass, like the real one)."""

    timestamps_us: object
    actor_trajectories: object
    driver_responses: object
    vec_map: object
    online_map: object
    ego_coords_rig_to_aabb_center: object
    ego_recorded_ground_truth_trajectory: object


def _plans_and_result(vec_map, online_map=None):
    timestamps_us = [0, 100_000, 200_000]
    onroad = _trajectory(timestamps_us, [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    wide = _trajectory(timestamps_us, [(0.0, 0.0), (10.0, 2.85), (20.0, 2.85)])
    response = DriverResponseAtTime(
        now_time_us=0,
        time_query_us=0,
        selected_trajectory=onroad,
        sampled_trajectories=[onroad, wide],
    )
    agent = _trajectory(timestamps_us, [(10.0, 0.0)] * 3)
    return _Result(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        actor_trajectories={"EGO": onroad, "agent": agent},
        driver_responses=SimpleNamespace(per_timestep_driver_responses=[response]),
        vec_map=vec_map,
        online_map=online_map,
        ego_coords_rig_to_aabb_center=SimpleNamespace(inverse=lambda: _Identity()),
        ego_recorded_ground_truth_trajectory=onroad,
    )


class _Identity:
    def __rmatmul__(self, pose):
        return pose


def _fake_online_map(index, snapshot_map):
    """An online map whose selection always returns ``index`` and its ``snapshot_map``."""
    return SimpleNamespace(
        select_snapshot=lambda *_args, **_kwargs: MapSelection(
            index,
            0.0,
            SelectionReason.SELECTED if index is not None else SelectionReason.DISTANCE,
        ),
        vector_map=lambda _index: snapshot_map,
        timestamps_us=np.arange(4),
    )


def test_clip_without_any_map_scores_collisions_and_omits_offroad() -> None:
    """No static or online map: collision channels only, so the tree knows no off-road verdict."""
    metrics = _metric_by_name(
        PlanTrajectoryScorer(_cfg()).calculate(_plans_and_result(vec_map=None))
    )

    assert metrics["plan/collision/k=0/h=0"].values == [True]
    assert metrics["plan/collision/k=1/h=0"].values == [False]
    assert not any(name.startswith("plan/offroad/") for name in metrics)
    assert "plan/map_snapshot_timestamp_us" not in metrics


def test_online_map_snapshot_scores_each_tick_when_it_covers_the_ego() -> None:
    """Without a static map the tick's online snapshot provides the lanes and road edges."""
    lane = _straight_lane()
    road_edge = SimpleNamespace(
        polyline=SimpleNamespace(
            points=np.asarray([[-100.0, 1.85, 0.0], [100.0, 1.85, 0.0]])
        )
    )
    snapshot_map = SimpleNamespace(
        lanes=[lane],
        search_kdtrees={
            vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane]),
            vec_map_elements.MapElementType.ROAD_EDGE: object(),
        },
        get_road_edges_within=lambda *_args, **_kwargs: [road_edge],
    )
    online_map = _fake_online_map(3, snapshot_map)
    cfg = _cfg()

    metrics = _metric_by_name(
        PlanTrajectoryScorer(cfg).calculate(_plans_and_result(None, online_map))
    )

    assert metrics["plan/offroad/k=0/h=0"].values == [False]
    assert metrics["plan/offroad/k=1/h=0"].values == [True]
    assert metrics["plan/collision/k=0/h=0"].values == [True]
    assert metrics["plan/map_snapshot_timestamp_us"].values == [3.0]
    assert metrics["plan/map_snapshot_timestamp_us"].valid == [True]


def test_drivable_area_uses_waypoint_clock_and_preserves_collision(tmp_path):
    from eval.scorers.offroad import OffRoadScorer

    edge = SimpleNamespace(
        polyline=SimpleNamespace(points=np.array([[0, 1.85, 0], [40, 1.85, 0]]))
    )
    road = SimpleNamespace(
        lanes=[],
        road_edges=[edge],
        search_kdtrees={vec_map_elements.MapElementType.ROAD_EDGE: object()},
        get_road_edges_within=lambda *_: [edge],
    )
    result = _plans_and_result(road)
    wide = result.driver_responses.per_timestep_driver_responses[
        0
    ].sampled_trajectories[1]
    result.actor_trajectories = {
        "EGO": wide,
        "parked": _trajectory([0, 100_000, 200_000], [(10, 2.85)] * 3),
    }
    result.actor_polygons = ActorPolygons.from_actor_trajectories(
        result.actor_trajectories
    )
    result.session_metadata = RolloutMetadata.SessionMetadata(
        scene={"source": {"clip": {"clip_id": "clip", "usdz_uuid": "pin"}}}
    )
    sidecar = {
        "artifact_id": "pin",
        "controls": [],
        "regions": [
            {
                "id": "legacy_lane_permit",
                "kind": "permit_wrong_lane",
                "elevation_m": 0,
                "source": "test",
                "polygon_xy": [[0, 0], [30, 0], [30, 5], [0, 5]],
                "heading_rad": 0,
            },
            {
                "id": "passage",
                "kind": "drivable_area",
                "elevation_m": 0,
                "source": "test",
                "polygon_xy": [[5, 0], [26, 0], [26, 5], [5, 5]],
                "start_us": 100_000,
                "end_us": 200_000,
            },
        ],
    }
    (tmp_path / "pin.json").write_text(
        json.dumps({"schema_version": 2, "scenes": {"clip@t0=AUTO": sidecar}})
    )
    cfg = _cfg()
    cfg.scorers.scenario_rules.annotations_path = str(tmp_path)
    metrics = _metric_by_name(PlanTrajectoryScorer(cfg).calculate(result))
    assert metrics["plan/offroad/k=1/h=0"].values == [False]
    assert metrics["plan/offroad/k=1/h=1"].values == [True]
    assert metrics["plan/collision/k=1/h=0"].values == [True]
    assert _metric_by_name(OffRoadScorer(cfg).calculate(result))["offroad"].values == [
        False,
        False,
        True,
    ]


def test_online_map_without_a_covering_snapshot_leaves_offroad_invalid() -> None:
    """A tick no snapshot covers has no off-road verdict; its other channels stay valid."""
    online_map = _fake_online_map(None, None)
    cfg = _cfg()

    metrics = _metric_by_name(
        PlanTrajectoryScorer(cfg).calculate(_plans_and_result(None, online_map))
    )

    assert metrics["plan/offroad/k=1/h=0"].valid == [False]
    assert metrics["plan/collision/k=1/h=0"].valid == [True]
    assert metrics["plan/map_snapshot_timestamp_us"].valid == [False]


def test_road_edge_only_snapshot_scores_offroad() -> None:
    """A snapshot with road edges but no lanes is usable: plans touching the edge are off-road."""
    road_edge = SimpleNamespace(
        polyline=SimpleNamespace(
            points=np.asarray([[-100.0, 1.85, 0.0], [100.0, 1.85, 0.0]])
        )
    )
    snapshot_map = SimpleNamespace(
        lanes=[],
        road_edges=[road_edge],
        search_kdtrees={vec_map_elements.MapElementType.ROAD_EDGE: object()},
        get_road_edges_within=lambda *_args, **_kwargs: [road_edge],
    )
    online_map = _fake_online_map(0, snapshot_map)

    metrics = _metric_by_name(
        PlanTrajectoryScorer(_cfg()).calculate(_plans_and_result(None, online_map))
    )

    assert metrics["plan/offroad/k=0/h=0"].values == [False]
    assert metrics["plan/offroad/k=1/h=0"].values == [True]
    assert metrics["plan/offroad/k=1/h=0"].valid == [True]


def test_online_map_is_used_when_the_static_map_is_unusable() -> None:
    """A rollout with an online map scores the plans on it, as ``OffRoadScorer`` does, even
    when the scene carries an empty static map."""
    lane = _straight_lane()
    road_edge = SimpleNamespace(
        polyline=SimpleNamespace(
            points=np.asarray([[-100.0, 1.85, 0.0], [100.0, 1.85, 0.0]])
        )
    )
    snapshot_map = SimpleNamespace(
        lanes=[lane],
        search_kdtrees={
            vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane]),
            vec_map_elements.MapElementType.ROAD_EDGE: object(),
        },
        get_road_edges_within=lambda *_args, **_kwargs: [road_edge],
    )
    online_map = _fake_online_map(0, snapshot_map)
    empty_static_map = SimpleNamespace(lanes=[], road_edges=[], search_kdtrees={})

    metrics = _metric_by_name(
        PlanTrajectoryScorer(_cfg()).calculate(
            _plans_and_result(empty_static_map, online_map)
        )
    )

    assert metrics["plan/offroad/k=0/h=0"].values == [False]
    assert metrics["plan/offroad/k=1/h=0"].values == [True]


def test_disabled_scorer_reports_nothing() -> None:
    """Without ``eval.plan_trajectories.enabled`` the sampled plans are not scored."""
    result = _plans_and_result(vec_map=None)

    assert PlanTrajectoryScorer(create_test_eval_config()).calculate(result) == []


def test_post_hoc_metrics_equal_the_shared_tick_scorer() -> None:
    """The post-rollout scorer is the per-tick scorer applied to every logged tick."""
    timestamps_us = [0, 100_000, 200_000, 300_000]
    onroad = _trajectory(
        timestamps_us, [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)]
    )
    wide = _trajectory(
        timestamps_us, [(0.0, 0.0), (10.0, 2.85), (20.0, 2.85), (30.0, 2.85)]
    )
    later_timestamps_us = [100_000, 200_000, 300_000, 400_000]
    later = _trajectory(
        later_timestamps_us, [(10.0, 0.0), (20.0, 0.0), (30.0, 0.0), (40.0, 0.0)]
    )
    later_wide = _trajectory(
        later_timestamps_us, [(10.0, 0.0), (20.0, 2.85), (30.0, 2.85), (40.0, 2.85)]
    )
    responses = [
        DriverResponseAtTime(
            now_time_us=0,
            time_query_us=0,
            selected_trajectory=onroad,
            sampled_trajectories=[onroad, wide],
        ),
        DriverResponseAtTime(
            now_time_us=100_000,
            time_query_us=100_000,
            selected_trajectory=later,
            sampled_trajectories=[later, later_wide],
        ),
    ]
    agent = _trajectory(timestamps_us, [(20.0, 0.0)] * 4)
    lane = _straight_lane()
    road_edge = SimpleNamespace(
        polyline=SimpleNamespace(
            points=np.asarray([[-100.0, 1.85, 0.0], [100.0, 1.85, 0.0]])
        )
    )
    vec_map = SimpleNamespace(
        lanes=[lane],
        search_kdtrees={
            vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane]),
            vec_map_elements.MapElementType.ROAD_EDGE: object(),
        },
        get_road_edges_within=lambda *_args, **_kwargs: [road_edge],
    )
    simulation_result = SimpleNamespace(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        actor_trajectories={"EGO": onroad, "agent": agent},
        driver_responses=SimpleNamespace(per_timestep_driver_responses=responses),
        vec_map=vec_map,
        online_map=None,
        ego_recorded_ground_truth_trajectory=onroad,
    )

    metrics = _metric_by_name(PlanTrajectoryScorer(_cfg()).calculate(simulation_result))
    scorer = PlanWorldScorer(
        other_trajectories=[agent],
        actor_timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        last_recorded_timestamp_us=timestamps_us[-1],
        map_source=StaticMapSource(vec_map),
        recorded_ego=onroad,
    )

    for step, response in enumerate(responses):
        ego_pose = onroad.interpolate_poses_list(
            np.asarray([response.now_time_us], dtype=np.uint64)
        )[0]
        scores = scorer.score(
            response.now_time_us, ego_pose, response.sampled_trajectories
        )
        for channel, values, valid in [
            ("collision", scores.collision, scores.valid),
            ("collision_rear", scores.collision_rear, scores.valid),
            ("collision_at_fault", scores.collision_at_fault, scores.valid),
            ("offroad", scores.offroad, scores.offroad_valid),
            ("lateral_dist_to_gt", scores.lateral_dist_to_gt, scores.valid),
            ("progress", scores.progress, scores.valid),
        ]:
            for plan_index in range(2):
                for horizon_index in range(3):
                    metric = metrics[f"plan/{channel}/k={plan_index}/h={horizon_index}"]
                    assert metric.values[step] == values[plan_index, horizon_index]
                    assert metric.valid[step] == bool(valid[plan_index, horizon_index])
    # The second tick's plan runs into the stopped agent one step later than the first's
    # and its last waypoint lies past the recording.
    assert metrics["plan/collision/k=0/h=1"].values == [True, False]
    assert metrics["plan/collision/k=0/h=0"].values == [False, True]
    assert metrics["plan/collision/k=0/h=2"].valid == [True, False]
    # A static map has no snapshots.
    assert metrics["plan/map_snapshot_timestamp_us"].valid == [False, False]


def test_at_fault_contacts_name_the_actor_by_its_index() -> None:
    """Each at-fault contact names its actor by its index in ``other_trajectories``, the index
    ``actors_at`` gives the same box; a plan scored on a given map matches ``score``."""
    timestamps_us = [0, 100_000, 200_000]
    plan = _trajectory(timestamps_us, [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    clear = _trajectory(timestamps_us, [(0.0, 0.0), (10.0, -6.0), (20.0, -6.0)])
    # Actor 0 appears after the recording; actors 1 and 2 stand where the plan is at 100 ms and
    # 200 ms.
    gone = _trajectory([500_000, 600_000], [(10.0, 0.0)] * 2)
    first = _trajectory(timestamps_us, [(10.0, 0.0)] * 3)
    second = _trajectory(timestamps_us, [(20.0, 0.0)] * 3)
    lane = _straight_lane()
    vec_map = SimpleNamespace(
        lanes=[lane],
        search_kdtrees={vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane])},
        get_road_edges_within=lambda *_args, **_kwargs: [],
    )
    scorer = PlanWorldScorer(
        other_trajectories=[gone, first, second],
        actor_timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        last_recorded_timestamp_us=timestamps_us[-1],
        map_source=StaticMapSource(vec_map),
        recorded_ego=plan,
    )
    ego_pose = plan.interpolate_poses_list(np.asarray([0], dtype=np.uint64))[0]

    scores = scorer.score(0, ego_pose, [plan, clear])

    assert scores.at_fault_actor.tolist() == [[1, 2], [-1, -1]]
    indices, footprints = scorer.actors_at(100_000)
    assert indices == [1, 2]
    assert footprints[0].centroid.x == pytest.approx(10.0)
    assert scores.map_snapshot_timestamp_us is None
    on_map = scorer.score_on_map(0, ego_pose, [plan, clear], vec_map)
    assert np.array_equal(on_map.collision_at_fault, scores.collision_at_fault)
    assert np.array_equal(on_map.offroad, scores.offroad)


def test_at_fault_actor_picks_lowest_index_and_ignores_rear_only() -> None:
    """Simultaneous at-fault contacts report the lowest actor index; rear-only contacts report -1."""
    timestamps_us = [0, 100_000]
    # Ego at h=0 spans x in [-1.25, 3.25], y in [-1, 1].
    plan = _trajectory(timestamps_us, [(0.0, 0.0), (1.0, 0.0)])
    rear = _trajectory(timestamps_us, [(-3.0, 0.0)] * 2)
    ahead_a = _trajectory(timestamps_us, [(5.0, 0.0)] * 2)
    ahead_b = _trajectory(timestamps_us, [(5.0, 0.2)] * 2)
    ego_pose = plan.get_pose(0)

    rear_only = PlanWorldScorer(
        other_trajectories=[rear],
        actor_timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        last_recorded_timestamp_us=timestamps_us[-1],
        map_source=None,
        recorded_ego=plan,
    ).score(0, ego_pose, [plan])
    assert rear_only.collision_rear.tolist() == [[True]]
    assert rear_only.collision_at_fault.tolist() == [[False]]
    assert rear_only.at_fault_actor.tolist() == [[-1]]

    mixed = PlanWorldScorer(
        other_trajectories=[rear, ahead_a, ahead_b],
        actor_timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        last_recorded_timestamp_us=timestamps_us[-1],
        map_source=None,
        recorded_ego=plan,
    ).score(0, ego_pose, [plan])
    assert mixed.collision_rear.tolist() == [[True]]
    assert mixed.collision_at_fault.tolist() == [[True]]
    assert mixed.at_fault_actor.tolist() == [[1]]


def test_empty_online_snapshot_reports_no_snapshot_and_score_on_map_leaves_offroad_invalid() -> (
    None
):
    """An UNOBSERVED (empty) snapshot leaves map_snapshot_timestamp_us invalid, and passing an
    empty VectorMap to score_on_map leaves offroad_valid False instead of marking it on-road.
    """
    empty_map = SimpleNamespace(lanes=[], road_edges=[], search_kdtrees={})
    assert usable_map(None) is None
    assert usable_map(empty_map) is None
    assert (
        usable_map(SimpleNamespace(lanes=[_straight_lane()], road_edges=[])) is not None
    )
    assert usable_map(SimpleNamespace(lanes=[], road_edges=[object()])) is not None

    online_map = _fake_online_map(2, empty_map)
    metrics = _metric_by_name(
        PlanTrajectoryScorer(_cfg()).calculate(_plans_and_result(None, online_map))
    )
    assert metrics["plan/offroad/k=0/h=0"].valid == [False]
    assert metrics["plan/map_snapshot_timestamp_us"].valid == [False]

    timestamps_us = [0, 100_000]
    plan = _trajectory(timestamps_us, [(0.0, 0.0), (10.0, 0.0)])
    scorer = PlanWorldScorer(
        other_trajectories=[],
        actor_timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        last_recorded_timestamp_us=timestamps_us[-1],
        map_source=None,
        recorded_ego=plan,
    )
    scores = scorer.score_on_map(0, plan.get_pose(0), [plan], empty_map)
    assert scores.offroad_valid.tolist() == [[False]]


def test_lane_union_near_deduplicates_and_caches_order_independently() -> None:
    """``lane_union_near`` unions lanes near the query points and returns None when none match."""
    timestamps_us = [0, 100_000]
    plan = _trajectory(timestamps_us, [(0.0, 0.0), (10.0, 0.0)])
    lane_a = _straight_lane()
    lane_b = SimpleNamespace(
        left_edge=None,
        center=SimpleNamespace(
            points=np.asarray([[x, 3.7, 0.0] for x in range(-100, 101, 2)], dtype=float)
        ),
    )
    vec_map = SimpleNamespace(
        lanes=[lane_a, lane_b],
        road_edges=[],
        search_kdtrees={
            vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane_a, lane_b])
        },
    )
    scorer = PlanWorldScorer(
        other_trajectories=[],
        actor_timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        last_recorded_timestamp_us=timestamps_us[-1],
        map_source=None,
        recorded_ego=plan,
    )

    union_ab = scorer.lane_union_near(
        vec_map, np.array([[0.0, -3.0, 0.0], [0.0, 6.0, 0.0]])
    )
    union_ba = scorer.lane_union_near(
        vec_map, np.array([[0.0, 6.0, 0.0], [0.0, -3.0, 0.0]])
    )
    assert union_ab is not None
    assert union_ab is union_ba
    assert len(scorer._lane_unions) == 1
    assert scorer.lane_union_near(vec_map, np.array([[0.0, 50.0, 0.0]])) is None
    assert (
        scorer.lane_union_near(
            SimpleNamespace(lanes=[], road_edges=[], search_kdtrees={}),
            np.array([[0.0, 0.0, 0.0]]),
        )
        is None
    )


def test_label_cushion_ramps_in_and_applies_inside_the_lane() -> None:
    """A plan hugging the road edge inside its lane is off-road once the ramped cushion exceeds its clearance."""
    timestamps_us = [0, 500_000, 1_000_000, 1_500_000]
    # Lane centre y=0, polygon y in [-1.85, 1.85], road edge at y=1.85; the ego box is 2.0 m wide.
    centred = _trajectory(timestamps_us, [(x, 0.0) for x in (0.0, 5.0, 10.0, 15.0)])
    hugging = _trajectory(
        timestamps_us, [(x, 0.55) for x in (0.0, 5.0, 10.0, 15.0)]
    )  # 0.30 m clear
    far_agent = _trajectory(timestamps_us, [(50.0, -30.0)] * 4)
    lane = _straight_lane()
    road_edge = SimpleNamespace(
        polyline=SimpleNamespace(
            points=np.asarray([[-100.0, 1.85, 0.0], [100.0, 1.85, 0.0]])
        )
    )
    vec_map = SimpleNamespace(
        lanes=[lane],
        search_kdtrees={
            vec_map_elements.MapElementType.ROAD_LANE: _lane_index([lane]),
            vec_map_elements.MapElementType.ROAD_EDGE: object(),
        },
        get_road_edges_within=lambda *_args, **_kwargs: [road_edge],
    )

    def labels(cushion_m: float, ramp_s: float) -> list[bool]:
        response = DriverResponseAtTime(
            now_time_us=0,
            time_query_us=0,
            selected_trajectory=centred,
            sampled_trajectories=[centred, hugging],
        )
        simulation_result = SimpleNamespace(
            timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
            actor_trajectories={"EGO": centred, "agent": far_agent},
            driver_responses=SimpleNamespace(per_timestep_driver_responses=[response]),
            vec_map=vec_map,
            online_map=None,
            ego_recorded_ground_truth_trajectory=centred,
        )
        metrics = _metric_by_name(
            PlanTrajectoryScorer(
                _cfg(offroad_cushion_m=cushion_m, offroad_cushion_ramp_s=ramp_s)
            ).calculate(simulation_result)
        )
        assert all(
            metrics[f"plan/offroad/k=0/h={h}"].values == [False] for h in range(3)
        )
        return [metrics[f"plan/offroad/k=1/h={h}"].values[0] for h in range(3)]

    # Without a cushion the hugging plan is on-road at every horizon (the lane contains it).
    assert labels(0.0, 1.0) == [False, False, False]
    # Cushion 0.5 m ramping over 1 s: 0.25 m at 0.5 s (clear), 0.5 m from 1 s on (off-road).
    assert labels(0.5, 1.0) == [False, True, True]
    # A 2 s ramp reaches 0.375 m only at 1.5 s.
    assert labels(0.5, 2.0) == [False, False, True]


def test_corridor_and_progress_follow_the_recorded_path() -> None:
    """``lateral_dist_to_gt`` and ``progress`` measure each plan as ``GroundTruthScorer``
    measures the drive: distance to the recorded path (past its end only sideways) and arc
    length along it from the executed ego's tick pose; the recorded ego's own progress over
    the same waypoint times is the reference."""
    timestamps_us = [0, 1_000_000, 2_000_000, 3_000_000]
    # The recording drives 10 m/s along y=0 and ends at x=20.
    recorded = _trajectory(timestamps_us[:3], [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    on_path = _trajectory(
        timestamps_us, [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (15.0, 0.0)]
    )
    # 3 m to the left of the path; at 3 s it overshoots the end by 10 m and stays 3 m aside.
    aside = _trajectory(
        timestamps_us, [(0.0, 0.0), (10.0, 3.0), (20.0, 3.0), (30.0, 3.0)]
    )
    response = DriverResponseAtTime(
        now_time_us=0,
        time_query_us=0,
        selected_trajectory=on_path,
        sampled_trajectories=[on_path, aside],
    )
    simulation_result = SimpleNamespace(
        timestamps_us=np.asarray(timestamps_us, dtype=np.uint64),
        actor_trajectories={"EGO": on_path},
        driver_responses=SimpleNamespace(per_timestep_driver_responses=[response]),
        vec_map=None,
        online_map=None,
        ego_recorded_ground_truth_trajectory=recorded,
    )

    metrics = _metric_by_name(PlanTrajectoryScorer(_cfg()).calculate(simulation_result))

    def values(channel: str, k: int) -> list[float]:
        return [metrics[f"plan/{channel}/k={k}/h={h}"].values[0] for h in range(3)]

    assert np.allclose(values("lateral_dist_to_gt", 0), [0.0, 0.0, 0.0])
    # Past the recording's end only the sideways offset counts, not the 10 m overshoot.
    assert np.allclose(values("lateral_dist_to_gt", 1), [3.0, 3.0, 3.0])
    assert np.allclose(values("progress", 0), [5.0, 10.0, 15.0])
    # Progress is the projection onto the recorded path, so it stops at the path's 20 m end.
    assert np.allclose(values("progress", 1), [10.0, 20.0, 20.0])
    reference = [metrics[f"plan/reference_progress/h={h}"] for h in range(3)]
    assert np.allclose([metric.values[0] for metric in reference[:2]], [10.0, 20.0])
    # The recording has no pose at 3 s.
    assert [metric.valid for metric in reference] == [[True], [True], [False]]


def test_sampled_plan_collision_requires_3d_overlap() -> None:
    plan = _trajectory([0, 100_000, 200_000], [(0, 0), (10, 0), (20, 0)])
    other = RenderableTrajectory(
        plan.timestamps_us,
        np.array([[0, 0, 0], [10, 0, 12], [20, 0, 0]]),
        plan.quaternions,
        plan.raabb,
    )
    scorer = PlanWorldScorer(
        other_trajectories=[other],
        actor_timestamps_us=plan.timestamps_us,
        last_recorded_timestamp_us=200_000,
        map_source=None,
        recorded_ego=plan,
    )
    scores = scorer.score(0, plan.get_pose(0), [plan])

    np.testing.assert_array_equal(scores.collision, [[False, True]])
    np.testing.assert_array_equal(scores.collision_at_fault, [[False, True]])
    np.testing.assert_array_equal(scores.valid, [[True, True]])
