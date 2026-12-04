# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Closed-loop behaviour of the track-based IDM predictor on synthetic straight-lane logs."""

from __future__ import annotations

import numpy as np
import pytest
from alpasim_grpc.v0 import common_pb2, traffic_pb2
from alpasim_trafficsim.track_idm.config import TrackIdmConfig
from alpasim_trafficsim.track_idm.idm import MIN_GAP_M
from alpasim_trafficsim.track_idm.predictor import (
    AgentMode,
    StepResult,
    TrackIdmPredictor,
)
from alpasim_utils.geometry import (
    Trajectory,
    trajectory_from_grpc,
    yaw_to_quat_components,
)

DT_US = 100_000
DT_S = 0.1
LENGTH = 4.5
WIDTH = 2.0
LOG_DURATION_S = 60.0
NUM_SAMPLES = 15


def _drive(
    x0: float,
    speed: float,
    *,
    stops: tuple[tuple[float, float], ...] = (),
    duration_s: float = LOG_DURATION_S,
) -> np.ndarray:
    """x(t) on the 0.1 s grid: constant speed, standing still inside the stop windows."""
    n = int(round(duration_s / DT_S)) + 1
    xs = np.empty(n)
    x = x0
    for i in range(n):
        xs[i] = x
        t = i * DT_S
        if not any(start <= t < end for start, end in stops):
            x += speed * DT_S
    return xs


def _ride(
    x0: float, v0: float, *, phases: tuple[tuple[float, float], ...], duration_s: float
) -> np.ndarray:
    """x(t) on the 0.1 s grid from an initial speed and ``(until_s, acceleration)`` phases."""
    n = int(round(duration_s / DT_S)) + 1
    xs = np.empty(n)
    x, v = x0, v0
    for i in range(n):
        xs[i] = x
        t = i * DT_S
        a = next((acc for until, acc in phases if t < until), 0.0)
        v = max(v + a * DT_S, 0.0)
        x += v * DT_S
    return xs


def _object(
    object_id: str,
    xs,
    ys,
    *,
    t0_us: int = 0,
    label_class: str = "automobile",
    size: tuple[float, float] = (LENGTH, WIDTH),
    is_static: bool = False,
) -> traffic_pb2.ObjectTrajectory:
    w, qx, qy, qz = yaw_to_quat_components(0.0)
    poses = [
        common_pb2.PoseAtTime(
            timestamp_us=t0_us + i * DT_US,
            pose=common_pb2.Pose(
                vec=common_pb2.Vec3(x=float(x), y=float(y), z=0.0),
                quat=common_pb2.Quat(w=w, x=qx, y=qy, z=qz),
            ),
        )
        for i, (x, y) in enumerate(zip(xs, ys, strict=True))
    ]
    return traffic_pb2.ObjectTrajectory(
        object_id=object_id,
        aabb=common_pb2.AABB(size_x=size[0], size_y=size[1], size_z=1.7),
        trajectory=common_pb2.Trajectory(poses=poses),
        is_static=is_static,
        label_class=label_class,
    )


def _lane_object(
    object_id: str, xs, *, y: float = 0.0, **kwargs
) -> traffic_pb2.ObjectTrajectory:
    return _object(object_id, xs, np.full(len(xs), y), **kwargs)


def _ego(xs, *, y: float = 0.0) -> traffic_pb2.ObjectTrajectory:
    return _lane_object("EGO", xs, y=y, label_class="")


def _far_ego() -> traffic_pb2.ObjectTrajectory:
    return _ego(_drive(0.0, 1.0), y=-500.0)


def _predictor(objects, *, handover_us: int = 0) -> TrackIdmPredictor:
    return TrackIdmPredictor(
        TrackIdmConfig(), logged_objects=objects, handover_time_us=handover_us
    )


def _logged(objects) -> dict[str, Trajectory]:
    return {o.object_id: trajectory_from_grpc(o.trajectory) for o in objects}


def _run(
    predictor: TrackIdmPredictor, trajectories, *, first_query_us: int, steps: int
) -> list[StepResult]:
    return [
        predictor.step(trajectories, first_query_us + n * DT_US) for n in range(steps)
    ]


def _x_at_query(result: StepResult, object_id: str, query_us: int) -> float:
    trajectory = result.trajectories[object_id]
    assert int(trajectory.timestamps_us[0]) == query_us
    return float(trajectory.positions[0, 0])


def _committed_xs(
    results: list[StepResult], object_id: str, first_query_us: int
) -> np.ndarray:
    return np.array(
        [
            _x_at_query(r, object_id, first_query_us + n * DT_US)
            for n, r in enumerate(results)
        ]
    )


def _first_idm_step(results: list[StepResult], object_id: str) -> int:
    return next(
        n for n, r in enumerate(results) if r.modes.get(object_id) is AgentMode.IDM
    )


def _assert_replays_log(
    result: StepResult, logged: Trajectory, object_id: str, query_us: int
) -> None:
    sample_ts = query_us + DT_US * np.arange(NUM_SAMPLES)
    expected_ts = [int(t) for t in sample_ts if int(t) in logged.time_range_us]
    if not expected_ts:
        assert object_id not in result.trajectories
        return
    out = result.trajectories[object_id]
    assert out.timestamps_us.tolist() == expected_ts
    expected = logged.interpolate(np.array(expected_ts, dtype=np.uint64))
    assert np.array_equal(out.positions, expected.positions)
    assert np.array_equal(out.quaternions, expected.quaternions)


def test_undisturbed_agents_replay_the_log_bit_for_bit() -> None:
    objects = [
        _far_ego(),
        _lane_object("cruising", _drive(0.0, 10.0)),
        _lane_object("stop-and-go", _drive(0.0, 8.0, stops=((2.0, 4.0),)), y=10.0),
        _lane_object(
            "late", _drive(0.0, 10.0, duration_s=5.0), y=20.0, t0_us=3_000_000
        ),
        _lane_object(
            "jogger", _drive(0.0, 3.0), y=30.0, label_class="person", size=(0.6, 0.6)
        ),
    ]
    first_query_us = 1_000_000
    predictor = _predictor(objects, handover_us=first_query_us - DT_US)
    logged = _logged(objects)

    results = _run(predictor, logged, first_query_us=first_query_us, steps=50)

    for n, result in enumerate(results):
        query_us = first_query_us + n * DT_US
        for object_id in ("cruising", "stop-and-go", "late", "jogger"):
            _assert_replays_log(result, logged[object_id], object_id, query_us)
        assert set(result.modes.values()) == {AgentMode.REPLAY}
        assert "jogger" not in result.modes
        assert ("late" in result.modes) == (
            (query_us - DT_US) in logged["late"].time_range_us
        )
        assert list(result.trajectories) == [
            o.object_id for o in objects[1:] if o.object_id in result.trajectories
        ]
    assert predictor.mode_counters == {
        AgentMode.REPLAY: sum(len(r.modes) for r in results),
        AgentMode.CONVERGE: 0,
        AgentMode.IDM: 0,
    }


def test_step_requires_consecutive_query_times_from_the_handover_on() -> None:
    objects = [_far_ego(), _lane_object("car", _drive(0.0, 10.0))]
    logged = _logged(objects)

    with pytest.raises(ValueError, match="one step"):
        _predictor(objects, handover_us=0).step(logged, 200_000)

    predictor = _predictor(objects, handover_us=0)
    predictor.step(logged, 100_000)
    with pytest.raises(ValueError, match="one step"):
        predictor.step(logged, 300_000)


def test_first_step_counts_from_the_last_replayed_query_when_handover_is_off_grid() -> (
    None
):
    objects = [_far_ego(), _lane_object("car", _drive(0.0, 10.0))]
    logged = _logged(objects)
    predictor = _predictor(objects, handover_us=DT_US + 31_600)
    predictor.replay(DT_US)

    with pytest.raises(ValueError, match="one step"):
        predictor.step(logged, 3 * DT_US)
    predictor.step(logged, 2 * DT_US)


def test_static_objects_pedestrians_and_short_tracks_stay_on_replay() -> None:
    objects = [
        _far_ego(),
        _lane_object("car", _drive(0.0, 10.0)),
        _object("parked", [40.0], [0.0], is_static=True),
        _lane_object(
            "walker", _drive(30.0, 1.0), label_class="person", size=(0.6, 0.6)
        ),
        _lane_object("creeper", _drive(48.0, 0.004)),
    ]
    predictor = _predictor(objects)
    logged = _logged(objects)
    first_query_us = 100_000

    results = _run(predictor, logged, first_query_us=first_query_us, steps=100)

    car_x = _committed_xs(results, "car", first_query_us)
    walker_x = _committed_xs(results, "walker", first_query_us)
    assert np.all(walker_x - car_x >= (LENGTH + 0.6) / 2)
    assert np.all(40.0 - car_x >= LENGTH)
    assert any(r.modes["car"] is AgentMode.IDM for r in results)
    for n, result in enumerate(results):
        query_us = first_query_us + n * DT_US
        assert set(result.modes) == {"car"}
        _assert_replays_log(result, logged["walker"], "walker", query_us)
        _assert_replays_log(result, logged["creeper"], "creeper", query_us)
        parked = result.trajectories["parked"]
        assert parked.timestamps_us.tolist() == [query_us]
        assert np.array_equal(parked.positions, logged["parked"].positions)
    # The walker's log crosses the parked car; a pedestrian never yields.
    assert walker_x[-1] + 0.3 > 40.0 - LENGTH / 2


def test_follower_brakes_for_a_stopping_leader_and_reconverges_after_it_leaves() -> (
    None
):
    objects = [
        _far_ego(),
        _lane_object("leader", _drive(0.0, 10.0, stops=((5.0, 8.0),), duration_s=12.0)),
        _lane_object("follower", _drive(-15.0, 10.0)),
    ]
    predictor = _predictor(objects)
    logged = _logged(objects)
    first_query_us = 100_000
    steps = 500

    results = _run(predictor, logged, first_query_us=first_query_us, steps=steps)

    leader_present = [n for n, r in enumerate(results) if "leader" in r.trajectories]
    assert leader_present == list(range(120))
    follower_x = _committed_xs(results, "follower", first_query_us)
    leader_x = _committed_xs(results[:120], "leader", first_query_us)
    assert np.all(leader_x - follower_x[:120] >= LENGTH)
    for n in leader_present:
        _assert_replays_log(
            results[n], logged["leader"], "leader", first_query_us + n * DT_US
        )

    speeds = np.diff(np.concatenate(([-15.0], follower_x))) / DT_S
    assert np.all(speeds >= -1e-3)
    assert np.max(np.abs(np.diff(speeds))) <= 6.0 * DT_S + 1e-2
    assert np.min(speeds) < 5.0
    assert any(r.modes["follower"] is AgentMode.IDM for r in results)

    settled = results[-100:]
    assert all(r.modes["follower"] is AgentMode.REPLAY for r in settled)
    for n, result in enumerate(settled, start=steps - 100):
        _assert_replays_log(
            result, logged["follower"], "follower", first_query_us + n * DT_US
        )
    assert predictor.mode_counters[AgentMode.CONVERGE] > 0


def test_agent_ignores_the_ego_behind_it_but_yields_to_the_ego_ahead() -> None:
    agent = _lane_object("agent", _drive(0.0, 10.0))
    first_query_us = 100_000

    tailgated = [_ego(_drive(-30.0, 20.0)), agent]
    logged = _logged(tailgated)
    results = _run(
        _predictor(tailgated), logged, first_query_us=first_query_us, steps=25
    )
    for n, result in enumerate(results):
        assert result.modes["agent"] is AgentMode.REPLAY
        _assert_replays_log(
            result, logged["agent"], "agent", first_query_us + n * DT_US
        )

    blocked = [_ego(_drive(40.0, 0.0)), agent]
    logged = _logged(blocked)
    results = _run(_predictor(blocked), logged, first_query_us=first_query_us, steps=80)
    assert any(r.modes["agent"] is AgentMode.IDM for r in results)
    assert np.all(40.0 - _committed_xs(results, "agent", first_query_us) >= LENGTH)

    # The ego the runtime drives, not the logged ego, is what agents react to.
    driven_away = dict(
        logged, EGO=trajectory_from_grpc(_ego(_drive(40.0, 10.0)).trajectory)
    )
    results = _run(
        _predictor(blocked), driven_away, first_query_us=first_query_us, steps=40
    )
    assert all(r.modes["agent"] is AgentMode.REPLAY for r in results)


def _platoon_behind_a_stopping_leader(
    ego_x0: float, *, with_f1: bool
) -> list[StepResult]:
    objects = [
        _ego(_drive(ego_x0, 10.0)),
        _lane_object("leader", _drive(0.0, 10.0, stops=((3.0, LOG_DURATION_S),))),
    ]
    if with_f1:
        objects.append(_lane_object("f1", _drive(-8.0, 10.0)))
    objects.append(_lane_object("f2", _drive(-16.0, 10.0)))
    return _run(_predictor(objects), _logged(objects), first_query_us=100_000, steps=80)


def test_nearer_to_ego_adjusts_first_and_the_next_follower_reacts_to_the_adjusted_plan() -> (
    None
):
    ego_ahead = _platoon_behind_a_stopping_leader(200.0, with_f1=True)
    f1_first = _first_idm_step(ego_ahead, "f1")
    f2_first = _first_idm_step(ego_ahead, "f2")
    assert f1_first <= f2_first

    xs = {oid: _committed_xs(ego_ahead, oid, 100_000) for oid in ("leader", "f1", "f2")}
    assert np.all(xs["leader"] - xs["f1"] >= LENGTH)
    assert np.all(xs["f1"] - xs["f2"] >= LENGTH)

    # Without f1 braking in front of it, f2 brakes later, for the leader alone.
    f2_alone = _platoon_behind_a_stopping_leader(200.0, with_f1=False)
    assert _first_idm_step(f2_alone, "f2") > f2_first

    # With the ego behind the platoon f2 is handled before f1 and checks f1's
    # not-yet-adjusted plan, so it reacts later than with the ego ahead.
    ego_behind = _platoon_behind_a_stopping_leader(-200.0, with_f1=True)
    assert _first_idm_step(ego_behind, "f2") > f2_first


def _bumper_gaps(leader_x: np.ndarray, follower_x: np.ndarray) -> np.ndarray:
    return leader_x - follower_x - LENGTH


def _speeds(xs: np.ndarray) -> np.ndarray:
    """Mean speed over each step from the committed positions."""
    return np.diff(xs) / DT_S


def test_ego_is_predicted_from_its_last_two_poses_with_the_logged_ego_box() -> None:
    agent = _lane_object("agent", _drive(0.0, 10.0))
    first_query_us = 100_000

    # Same speed 8 m ahead: a constant-velocity ego never conflicts.
    same_speed = [_ego(_drive(8.0, 10.0)), agent]
    results = _run(
        _predictor(same_speed),
        _logged(same_speed),
        first_query_us=first_query_us,
        steps=30,
    )
    assert all(r.modes["agent"] is AgentMode.REPLAY for r in results)

    # The same ego braking at 4 m/s^2 closes the gap: the agent brakes and stays behind.
    braking = dict(
        _logged(same_speed),
        EGO=trajectory_from_grpc(
            _ego(
                _ride(8.0, 10.0, phases=((2.5, -4.0),), duration_s=LOG_DURATION_S)
            ).trajectory
        ),
    )
    results = _run(
        _predictor(same_speed), braking, first_query_us=first_query_us, steps=60
    )
    assert any(r.modes["agent"] is AgentMode.IDM for r in results)
    ego_x = np.array(
        [
            float(braking["EGO"].interpolate_pose(first_query_us + n * DT_US).vec3[0])
            for n in range(60)
        ]
    )
    assert np.all(
        _bumper_gaps(ego_x, _committed_xs(results, "agent", first_query_us)) > 0.0
    )

    # The ego's box comes from its logged AABB: a 12 m ego 8 m ahead already touches.
    long_ego = _lane_object(
        "EGO", _drive(8.0, 10.0), label_class="", size=(12.0, WIDTH)
    )
    results = _run(
        _predictor([long_ego, agent]),
        _logged([long_ego, agent]),
        first_query_us=first_query_us,
        steps=5,
    )
    assert results[0].modes["agent"] is AgentMode.IDM


def test_first_idm_step_brakes_for_the_leader_speed_at_the_conflict_sample() -> None:
    # The leader's plan stops at t = 5 s while it still cruises now; the
    # follower 8 m behind must brake for the stopped box, not for a 10 m/s leader.
    objects = [
        _far_ego(),
        _lane_object("leader", _drive(8.0, 10.0, stops=((5.0, LOG_DURATION_S),))),
        _lane_object("follower", _drive(0.0, 10.0)),
    ]
    first_query_us = 100_000
    results = _run(
        _predictor(objects), _logged(objects), first_query_us=first_query_us, steps=120
    )

    first_idm = _first_idm_step(results, "follower")
    assert first_idm < 50
    speed_changes = np.diff(_speeds(_committed_xs(results, "follower", first_query_us)))
    b_max_step = TrackIdmConfig().idm.b_max * DT_S
    # Mean speeds straddle the steps: half a b_max step, then full b_max steps.
    assert speed_changes[first_idm - 2] == pytest.approx(-0.5 * b_max_step, abs=1e-4)
    assert speed_changes[first_idm - 1] == pytest.approx(-b_max_step, abs=1e-4)
    gaps = _bumper_gaps(
        _committed_xs(results, "leader", first_query_us),
        _committed_xs(results, "follower", first_query_us),
    )
    assert gaps.min() >= TrackIdmConfig().idm.s0


def test_articulated_vehicle_logged_in_contact_replays_until_its_front_half_brakes() -> (
    None
):
    tractor = _lane_object(
        "tractor", _drive(0.0, 10.0), label_class="truck", size=(6.0, 2.5)
    )
    trailer = _lane_object(
        "trailer", _drive(-9.1, 10.0), label_class="trailer", size=(12.0, 2.5)
    )
    first_query_us = 100_000

    undisturbed = [_far_ego(), tractor, trailer]
    predictor = _predictor(undisturbed)
    logged = _logged(undisturbed)
    results = _run(predictor, logged, first_query_us=first_query_us, steps=100)
    for n, result in enumerate(results):
        assert result.modes == {
            "tractor": AgentMode.REPLAY,
            "trailer": AgentMode.REPLAY,
        }
        for object_id in ("tractor", "trailer"):
            _assert_replays_log(
                result, logged[object_id], object_id, first_query_us + n * DT_US
            )
    assert predictor.logged_contacts == {("tractor", "trailer")}

    blocked = [_ego(_drive(80.0, 0.0)), tractor, trailer]
    results = _run(
        _predictor(blocked), _logged(blocked), first_query_us=first_query_us, steps=150
    )
    tractor_x = _committed_xs(results, "tractor", first_query_us)
    trailer_x = _committed_xs(results, "trailer", first_query_us)
    assert any(r.modes["trailer"] is AgentMode.IDM for r in results)
    assert np.all(80.0 - tractor_x - (LENGTH + 6.0) / 2 > 0.0)
    # The trailer never gets closer to the tractor than the log had it.
    assert np.all(tractor_x - trailer_x >= 9.1 - 1e-3)


def test_catching_up_follower_keeps_a_time_headway_and_survives_a_hard_ego_brake() -> (
    None
):
    # The ego stands at 30 m until t = 6 s, accelerates at 3 m/s^2 to 10 m/s,
    # cruises and brakes at -8 m/s^2 from t = 16 s. The follower's log cruises
    # through all of it, so once blocked it keeps chasing a reference ahead of the ego.
    ego_xs = _ride(
        30.0,
        0.0,
        phases=((6.0, 0.0), (6.0 + 10.0 / 3.0, 3.0), (16.0, 0.0), (16.0 + 1.25, -8.0)),
        duration_s=40.0,
    )
    objects = [
        _ego(ego_xs),
        _lane_object("follower", _drive(0.0, 10.0, duration_s=40.0)),
    ]
    first_query_us = 100_000
    steps = 380
    logged = _logged(objects)
    results = _run(
        _predictor(objects), logged, first_query_us=first_query_us, steps=steps
    )

    follower_x = _committed_xs(results, "follower", first_query_us)
    ego_x = np.array(
        [
            float(logged["EGO"].interpolate_pose(first_query_us + n * DT_US).vec3[0])
            for n in range(steps)
        ]
    )
    gaps = _bumper_gaps(ego_x, follower_x)
    speeds = _speeds(follower_x)
    cfg = TrackIdmConfig()
    assert gaps.min() >= cfg.idm.s0
    # While the ego cruises (t = 14..16 s) the follower sits about one headway behind.
    cruising = slice(140, 160)
    assert np.all(gaps[cruising] >= cfg.headway_s * 10.0)
    assert np.all(gaps[cruising] <= 1.5 * cfg.headway_s * 10.0)
    assert np.all(np.abs(speeds[cruising] - 10.0) <= 0.5)
    # The ego's -8 m/s^2 stop is survived with room to spare.
    assert gaps[160:200].min() >= cfg.idm.s0
    assert speeds.min() >= -1e-6
    assert np.max(np.abs(np.diff(speeds))) <= cfg.idm.b_max * DT_S + 1e-4


def test_follower_waits_for_a_restarting_leader_at_the_standstill_gap() -> None:
    # The leader stops instantly at t = 3 s and pulls away at 2 m/s^2 from t = 8 s.
    leader_xs = np.concatenate(
        (
            _drive(15.0, 10.0, duration_s=3.0)[:-1],
            _ride(45.0, 0.0, phases=((5.0, 0.0), (10.0, 2.0)), duration_s=37.0),
        )
    )
    objects = [
        _far_ego(),
        _lane_object("leader", leader_xs),
        _lane_object("follower", _drive(0.0, 10.0, duration_s=40.0)),
    ]
    first_query_us = 100_000
    results = _run(
        _predictor(objects), _logged(objects), first_query_us=first_query_us, steps=390
    )

    gaps = _bumper_gaps(
        _committed_xs(results, "leader", first_query_us),
        _committed_xs(results, "follower", first_query_us),
    )
    assert gaps.min() >= TrackIdmConfig().idm.s0
    # At standstill (t = 7 s) the follower has settled near the IDM standstill gap.
    assert gaps[70] <= TrackIdmConfig().idm.s0 + 1.0


def test_disturbed_agent_drives_to_its_track_end_after_its_log_ends_then_disappears() -> (
    None
):
    blocker = _lane_object("blocker", np.full(41, 30.0))  # stands at 30 m for 4 s
    follower = _lane_object("follower", _drive(0.0, 10.0, duration_s=6.0))
    objects = [_far_ego(), blocker, follower]
    first_query_us = 100_000
    steps = 200
    results = _run(
        _predictor(objects),
        _logged(objects),
        first_query_us=first_query_us,
        steps=steps,
    )

    present = [n for n, r in enumerate(results) if "follower" in r.trajectories]
    assert present == list(range(present[-1] + 1))
    assert present[-1] >= 60  # still driving after its own log ended at t = 6 s
    xs = _committed_xs(results[: present[-1] + 1], "follower", first_query_us)
    # Held behind the blocker while it stands (t < 4 s) ...
    assert any(results[n].modes["follower"] is AgentMode.IDM for n in range(40))
    assert xs[:40].max() < 30.0 - LENGTH
    # ... then on to the logged last position, past its own log end.
    assert np.all(np.diff(xs[40:]) > 0.0)
    assert 60.0 - xs[-1] <= 12.0 * DT_S + 1e-6
    # The step that carries it past the end is its last agent-step; then it is gone.
    assert results[present[-1] + 1].modes == {"follower": AgentMode.CONVERGE}
    for result in results[present[-1] + 1 :]:
        assert "follower" not in result.trajectories
    for result in results[present[-1] + 2 :]:
        assert result.modes == {}


def test_minimum_gap_floor_is_the_idm_evaluation_gap() -> None:
    assert MIN_GAP_M == 0.1
