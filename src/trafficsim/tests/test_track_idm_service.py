# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Black-box gRPC tests for the track-based IDM traffic service."""

from __future__ import annotations

import re
from concurrent import futures
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import pytest
from alpasim_grpc.v0 import common_pb2, traffic_pb2, traffic_pb2_grpc
from alpasim_trafficsim.grpc.track_idm_servicer import TrackIdmTrafficServicer
from alpasim_trafficsim.track_idm.config import TrackIdmConfig
from alpasim_trafficsim.track_idm.predictor import TrackIdmPredictor
from alpasim_utils.geometry import trajectory_from_grpc, trajectory_to_grpc
from loguru import logger

import grpc

DT_US = 100_000
DT_S = 0.1
LOG_DURATION_S = 30.0
HANDOVER_US = 1_500_000
LENGTH = 4.5
WIDTH = 2.0
NUM_SAMPLES = 15
LEADER_STOP_X = 50.0


def _drive(x0: float, speed: float, *, stop_at_s: float | None = None) -> np.ndarray:
    """x(t) on the 0.1 s grid: constant speed, standing still from ``stop_at_s`` on."""
    n = int(round(LOG_DURATION_S / DT_S)) + 1
    xs = np.empty(n)
    x = x0
    for i in range(n):
        xs[i] = x
        if stop_at_s is None or i * DT_S < stop_at_s:
            x += speed * DT_S
    return xs


def _object(
    object_id: str,
    xs,
    *,
    y: float = 0.0,
    label_class: str = "automobile",
    is_static: bool = False,
) -> traffic_pb2.ObjectTrajectory:
    poses = [
        common_pb2.PoseAtTime(
            timestamp_us=i * DT_US,
            pose=common_pb2.Pose(
                vec=common_pb2.Vec3(x=float(x), y=y, z=0.0),
                quat=common_pb2.Quat(w=1.0, x=0.0, y=0.0, z=0.0),
            ),
        )
        for i, x in enumerate(xs)
    ]
    return traffic_pb2.ObjectTrajectory(
        object_id=object_id,
        aabb=common_pb2.AABB(size_x=LENGTH, size_y=WIDTH, size_z=1.7),
        trajectory=common_pb2.Trajectory(poses=poses),
        is_static=is_static,
        label_class=label_class,
    )


def _logged_scene() -> list[traffic_pb2.ObjectTrajectory]:
    """A follower whose log drives through a leader that stops at 50 m; the ego is far away."""
    return [
        _object("EGO", _drive(0.0, 1.0), y=-500.0, label_class=""),
        _object("leader", _drive(20.0, 10.0, stop_at_s=3.0)),
        _object("follower", _drive(0.0, 10.0)),
        _object("parked", [-20.0], y=10.0, is_static=True),
    ]


def _session_request(
    logged: list[traffic_pb2.ObjectTrajectory], *, session_uuid: str = "session-1"
) -> traffic_pb2.TrafficSessionRequest:
    return traffic_pb2.TrafficSessionRequest(
        session_uuid=session_uuid,
        scene_id="clipgt-test-scene",
        logged_object_trajectories=logged,
        handover_time_us=HANDOVER_US,
    )


def _simulate_request(time_query_us: int) -> traffic_pb2.TrafficRequest:
    """The runtime's request: the ego pose at the query time only (here: the logged ego)."""
    ego_pose = common_pb2.PoseAtTime(
        timestamp_us=time_query_us,
        pose=common_pb2.Pose(
            vec=common_pb2.Vec3(x=time_query_us / 1e6, y=-500.0, z=0.0),
            quat=common_pb2.Quat(w=1.0, x=0.0, y=0.0, z=0.0),
        ),
    )
    return traffic_pb2.TrafficRequest(
        session_uuid="session-1",
        time_query_us=time_query_us,
        object_trajectory_updates=[
            traffic_pb2.ObjectTrajectoryUpdate(
                object_id="EGO", trajectory=common_pb2.Trajectory(poses=[ego_pose])
            )
        ],
    )


@contextmanager
def _serve() -> Iterator[traffic_pb2_grpc.TrafficServiceStub]:
    servicer = TrackIdmTrafficServicer(config=TrackIdmConfig())
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    traffic_pb2_grpc.add_TrafficServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("localhost:0")
    server.start()
    channel = grpc.insecure_channel(f"localhost:{port}")
    try:
        grpc.channel_ready_future(channel).result(timeout=5)
        yield traffic_pb2_grpc.TrafficServiceStub(channel)
    finally:
        channel.close()
        server.stop(0)


@contextmanager
def _captured_log() -> Iterator[list[str]]:
    messages: list[str] = []
    handler_id = logger.add(messages.append, format="{message}")
    try:
        yield messages
    finally:
        logger.remove(handler_id)


def test_replays_the_log_until_handover_then_the_follower_brakes_for_the_stopped_leader() -> (
    None
):
    logged = _logged_scene()
    trajectories = {o.object_id: trajectory_from_grpc(o.trajectory) for o in logged}
    with _serve() as stub:
        stub.start_session(_session_request(logged))

        for query_us in range(1_000_000, HANDOVER_US + 1, DT_US):
            response = stub.simulate(_simulate_request(query_us))
            updates = {
                u.object_id: u.trajectory for u in response.object_trajectory_updates
            }
            assert list(updates) == ["leader", "follower", "parked"]
            for object_id in ("leader", "follower"):
                expected = trajectories[object_id].interpolate(
                    np.array([query_us], dtype=np.uint64)
                )
                assert updates[object_id] == trajectory_to_grpc(expected)
            assert [p.timestamp_us for p in updates["parked"].poses] == [query_us]
            assert updates["parked"].poses[0].pose == logged[3].trajectory.poses[0].pose

        query_times = list(range(HANDOVER_US + DT_US, 12_000_001, DT_US))
        leader_x, follower_x = [], []
        for query_us in query_times:
            response = stub.simulate(_simulate_request(query_us))
            updates = {
                u.object_id: u.trajectory for u in response.object_trajectory_updates
            }
            assert list(updates) == ["leader", "follower", "parked"]
            for object_id in ("leader", "follower"):
                assert [p.timestamp_us for p in updates[object_id].poses] == [
                    query_us + k * DT_US for k in range(NUM_SAMPLES)
                ]
            assert [p.timestamp_us for p in updates["parked"].poses] == [query_us]
            leader_x.append(updates["leader"].poses[0].pose.vec.x)
            follower_x.append(updates["follower"].poses[0].pose.vec.x)
        with _captured_log() as messages:
            stub.close_session(
                traffic_pb2.TrafficSessionCloseRequest(session_uuid="session-1")
            )
        closed = next(m for m in messages if "close_session: session=session-1" in m)
        counters = {
            key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", closed)
        }
        assert counters["idm"] > 0
        assert counters["replay"] > 0
        assert counters["logged_contact_pairs"] == 0

    leader_x = np.array(leader_x)
    follower_x = np.array(follower_x)
    logged_follower_x = (
        trajectories["follower"]
        .interpolate(np.array(query_times, dtype=np.uint64))
        .positions[:, 0]
    )
    assert leader_x[-1] == pytest.approx(LEADER_STOP_X)
    assert logged_follower_x[-1] > LEADER_STOP_X + LENGTH
    assert np.all(leader_x - follower_x >= LENGTH)
    speeds = np.diff(follower_x) / DT_S
    assert speeds.min() < 5.0
    assert np.all(speeds >= -1e-6)


def test_simulate_rejects_a_query_off_the_step_grid_after_handover() -> None:
    with _serve() as stub:
        stub.start_session(_session_request(_logged_scene()))
        with pytest.raises(grpc.RpcError) as exc:
            stub.simulate(_simulate_request(HANDOVER_US + 2 * DT_US))
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "one step" in exc.value.details()

        stub.simulate(_simulate_request(HANDOVER_US + DT_US))

        with pytest.raises(grpc.RpcError) as exc:
            stub.simulate(_simulate_request(HANDOVER_US + 3 * DT_US))
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "one step" in exc.value.details()


def test_start_session_requires_logged_ego_trajectory_and_a_handover_time() -> None:
    with _serve() as stub:
        with pytest.raises(grpc.RpcError) as exc:
            stub.start_session(_session_request(_logged_scene()[1:]))
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "EGO" in exc.value.details()

        request = _session_request(_logged_scene())
        request.handover_time_us = 0
        with pytest.raises(grpc.RpcError) as exc:
            stub.start_session(request)
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "handover_time_us" in exc.value.details()


def test_simulate_without_the_ego_update_is_a_request_error() -> None:
    """Handed over at the log's end, the first step needs an ego pose the log does not have."""
    with _serve() as stub:
        request = _session_request(_logged_scene())
        request.handover_time_us = int(LOG_DURATION_S * 1_000_000)
        stub.start_session(request)
        bare = traffic_pb2.TrafficRequest(
            session_uuid="session-1",
            time_query_us=request.handover_time_us + DT_US,
        )
        with pytest.raises(grpc.RpcError) as exc:
            stub.simulate(bare)
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "EGO trajectory must cover" in exc.value.details()


def test_internal_failures_in_a_step_surface_as_internal(monkeypatch) -> None:
    def boom(self, closed_loop_trajectories, query_ts_us):
        raise RuntimeError("synthetic step failure")

    monkeypatch.setattr(TrackIdmPredictor, "step", boom)
    with _serve() as stub:
        stub.start_session(_session_request(_logged_scene()))
        with _captured_log() as messages:
            with pytest.raises(grpc.RpcError) as exc:
                stub.simulate(_simulate_request(HANDOVER_US + DT_US))
        assert exc.value.code() == grpc.StatusCode.INTERNAL
        assert "synthetic step failure" in exc.value.details()
        assert any("simulate failed: session=session-1" in m for m in messages)


def test_metadata_needs_no_history() -> None:
    with _serve() as stub:
        metadata = stub.get_metadata(common_pb2.Empty())
        assert metadata.version_id.version_id == "track-idm-traffic-service"
        assert metadata.minimum_history_length_us == 0
