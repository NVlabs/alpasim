# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Black-box gRPC tests for the CATK traffic service."""

from __future__ import annotations

import threading
from concurrent import futures
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest
import torch
from alpasim_grpc.v0 import common_pb2, traffic_pb2, traffic_pb2_grpc
from alpasim_trafficsim.grpc.catk_predictor import CatkPredictionUnavailableError
from alpasim_trafficsim.grpc.catk_servicer import CatkTrafficServicer
from alpasim_trafficsim.grpc.config import CatkLoaderConfig
from alpasim_trafficsim.grpc.session import history as history_module
from alpasim_trafficsim.grpc.session.history import _resample_trajectory_history
from alpasim_trafficsim.grpc.session.updates import merge_trajectory
from alpasim_utils.geometry import trajectory_from_grpc
from alpasim_utils.scene_artifact_headers import scene_artifact_metadata

import grpc

DT_US = 100_000
MIN_HISTORY = 16
PREDICTION_STEPS = 15
DEFAULT_CLIP_ID = "clipgt-test-scene"


def _artifact_path(clip_id: str) -> str:
    return f"/scenes/{clip_id}.usdz"


class FakeDataSourceLoader:
    """Returns data handles for clips whose artifact sits at ``_artifact_path``."""

    def __init__(self, clip_ids: list[str] | None = None) -> None:
        self.source_ids = set(clip_ids or [DEFAULT_CLIP_ID])

    def __call__(self, clip_id: str, artifact_path: str) -> str:
        if clip_id not in self.source_ids or artifact_path != _artifact_path(clip_id):
            raise FileNotFoundError(artifact_path)
        return clip_id


class _ArtifactMetadataInterceptor(grpc.UnaryUnaryClientInterceptor):
    """Names each clip-bearing request's artifact, as the runtime does."""

    def intercept_unary_unary(self, continuation, client_call_details, request):
        clip_id = getattr(request, "scene_id", "")
        if clip_id:
            client_call_details = client_call_details._replace(
                metadata=scene_artifact_metadata(clip_id, _artifact_path(clip_id))
            )
        return continuation(client_call_details, request)


class FakeSceneAdapter:
    """Returns a fixed base env_data for any accepted data source."""

    def __init__(self, env_data: dict[str, Any]) -> None:
        self._env_data = env_data

    def load(self, data_source: Any) -> dict[str, Any]:
        del data_source
        return self._env_data


class NoopPredictor:
    """Never predicts; used to exercise the CATK-unavailable error path."""

    def __init__(self, *, predict_static: bool = True) -> None:
        self.predict_static = predict_static

    def run_inference(self, env_data: dict[str, Any]) -> dict[str, Any]:
        del env_data
        raise CatkPredictionUnavailableError(
            "No usable map geometry was found within 100 m of the current ego "
            "position; CATK cannot produce predictions"
        )


class RecordingPredictor:
    """Records each run_inference (configured steps, curr_t); empty predictions."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []
        self.predict_static = True

    def run_inference(self, env_data: dict[str, Any]) -> dict[str, Any] | None:
        self.calls.append((PREDICTION_STEPS, int(env_data["env"].get("curr_t", 0))))
        return {
            "agent_future_xyz": torch.zeros((0, PREDICTION_STEPS, 3)),
            "agent_future_heading": torch.zeros((0, PREDICTION_STEPS)),
            "agent_future_valid_mask": torch.zeros(
                (0, PREDICTION_STEPS), dtype=torch.bool
            ),
        }

    @staticmethod
    def apply_predictions_to_env(
        session_state: Any, *, future_step_indices: list[int], actions: dict[str, Any]
    ) -> list[int]:
        del actions
        env_data = session_state.env_data
        agents = env_data["agents"]
        total_agents = int(agents["xyz"].shape[0])
        if total_agents == 0:
            return future_step_indices
        for step_idx in future_step_indices:
            prev_step_idx = max(step_idx - 1, 0)
            agents["xyz"][:, step_idx, :] = agents["xyz"][:, prev_step_idx, :]
            agents["heading"][:, step_idx] = agents["heading"][:, prev_step_idx]
            agents["valid_mask"][:, step_idx] = agents["valid_mask"][:, prev_step_idx]
        return future_step_indices


class LinearPredictor(RecordingPredictor):
    """Predicts agent x == future-timestamp-in-seconds (a unique value per step)."""

    def run_inference(self, env_data: dict[str, Any]) -> dict[str, Any] | None:
        curr_t = int(env_data["env"].get("curr_t", 0))
        self.calls.append((PREDICTION_STEPS, curr_t))
        sample_start_t_us = int(env_data["env"]["sample_start_t_us"])
        current_ts_us = sample_start_t_us + curr_t * DT_US
        future_ts_s = torch.tensor(
            [
                (current_ts_us + ((offset + 1) * DT_US)) / 1_000_000.0
                for offset in range(PREDICTION_STEPS)
            ],
            dtype=torch.float32,
        )
        xyz = torch.zeros((1, PREDICTION_STEPS, 3), dtype=torch.float32)
        xyz[0, :, 0] = future_ts_s
        return {
            "agent_future_xyz": xyz,
            "agent_future_heading": torch.zeros((1, PREDICTION_STEPS)),
            "agent_future_valid_mask": torch.ones(
                (1, PREDICTION_STEPS), dtype=torch.bool
            ),
        }

    @staticmethod
    def apply_predictions_to_env(
        session_state: Any, *, future_step_indices: list[int], actions: dict[str, Any]
    ) -> None:
        env_data = session_state.env_data
        for offset, step_idx in enumerate(future_step_indices):
            env_data["agents"]["xyz"][0, step_idx, :] = actions["agent_future_xyz"][
                0, offset, :
            ]
            env_data["agents"]["heading"][0, step_idx] = actions[
                "agent_future_heading"
            ][0, offset]
            env_data["agents"]["valid_mask"][0, step_idx] = actions[
                "agent_future_valid_mask"
            ][0, offset]


class BlockingPredictor(RecordingPredictor):
    """Blocks the first inference until released so concurrency can be observed."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.first_started = threading.Event()
        self.second_started = threading.Event()
        self.release_first = threading.Event()

    def run_inference(self, env_data: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            self.calls.append((PREDICTION_STEPS, int(env_data["env"].get("curr_t", 0))))
            call_count = len(self.calls)
        if call_count == 1:
            self.first_started.set()
            if not self.release_first.wait(timeout=2.0):
                raise TimeoutError("timed out waiting to release first inference")
        elif call_count == 2:
            self.second_started.set()
        return {
            "agent_future_xyz": torch.zeros((0, PREDICTION_STEPS, 3)),
            "agent_future_heading": torch.zeros((0, PREDICTION_STEPS)),
            "agent_future_valid_mask": torch.zeros(
                (0, PREDICTION_STEPS), dtype=torch.bool
            ),
        }


class ExplodingPredictor(NoopPredictor):
    """Raises during inference to exercise the simulate INTERNAL error path."""

    def run_inference(self, env_data: dict[str, Any]) -> dict[str, Any] | None:
        del env_data
        raise RuntimeError("boom: model inference failed")


def _make_env_data(*, num_agents: int = 0, steps: int = 1) -> dict[str, Any]:
    return {
        "env": {},
        "metadata": {
            "t0_us": 0,
            "obstacle_class_name_2_id": {"car": 1, "others": 0},
        },
        "ego": {
            "xyz": torch.zeros((steps, 3), dtype=torch.float32),
            "heading": torch.zeros((steps,), dtype=torch.float32),
            "lwh": torch.tensor([4.5, 2.0, 1.7], dtype=torch.float32),
        },
        "agents": {
            "xyz": torch.zeros((num_agents, steps, 3), dtype=torch.float32),
            "heading": torch.zeros((num_agents, steps), dtype=torch.float32),
            "valid_mask": torch.zeros((num_agents, steps), dtype=torch.bool),
            "lwh": torch.ones((num_agents, 3), dtype=torch.float32),
            "track_ids": torch.arange(1, num_agents + 1, dtype=torch.long),
            "class_ids": torch.ones((num_agents,), dtype=torch.long),
            "num_obstacles": num_agents,
        },
        "map": {},
    }


def _pose(
    timestamp_us: int, *, x: float | None = None, y: float = 0.0, z: float = 0.0
) -> common_pb2.PoseAtTime:
    x = float(timestamp_us) / 1_000_000.0 if x is None else float(x)
    return common_pb2.PoseAtTime(
        timestamp_us=timestamp_us,
        pose=common_pb2.Pose(
            vec=common_pb2.Vec3(x=x, y=y, z=z),
            quat=common_pb2.Quat(w=1.0, x=0.0, y=0.0, z=0.0),
        ),
    )


def _ego_trajectory(*, end_us: int = 3_000_000) -> common_pb2.Trajectory:
    trajectory = common_pb2.Trajectory()
    trajectory.poses.extend(_pose(ts) for ts in range(0, end_us + 1, DT_US))
    return trajectory


def _ego_object() -> traffic_pb2.ObjectTrajectory:
    return traffic_pb2.ObjectTrajectory(
        object_id="EGO",
        aabb=common_pb2.AABB(size_x=4.5, size_y=2.0, size_z=1.7),
        trajectory=_ego_trajectory(),
    )


def _moving_object(object_id: str = "moving-1") -> traffic_pb2.ObjectTrajectory:
    return traffic_pb2.ObjectTrajectory(
        object_id=object_id,
        aabb=common_pb2.AABB(size_x=4.5, size_y=2.0, size_z=1.7),
        trajectory=_ego_trajectory(),
        is_static=False,
    )


def _static_object(
    *, object_id: str = "static-1", x: float = 10.0, y: float = 1.0, z: float = 0.5
) -> traffic_pb2.ObjectTrajectory:
    return traffic_pb2.ObjectTrajectory(
        object_id=object_id,
        aabb=common_pb2.AABB(size_x=4.5, size_y=2.0, size_z=1.7),
        trajectory=common_pb2.Trajectory(poses=[_pose(0, x=x, y=y, z=z)]),
        is_static=True,
    )


def _ego_update(
    timestamp_us: int,
    *,
    end_us: int | None = None,
) -> traffic_pb2.ObjectTrajectoryUpdate:
    poses = [_pose(timestamp_us)]
    if end_us is not None and end_us != timestamp_us:
        poses.append(_pose(end_us))
    return traffic_pb2.ObjectTrajectoryUpdate(
        object_id="EGO",
        trajectory=common_pb2.Trajectory(poses=poses),
    )


def test_merge_trajectory_replaces_existing_future_segment() -> None:
    existing = trajectory_from_grpc(
        common_pb2.Trajectory(
            poses=[
                _pose(100_000, x=1.0),
                _pose(200_000, x=2.0),
                _pose(300_000, x=3.0),
            ]
        )
    )
    incoming = trajectory_from_grpc(
        common_pb2.Trajectory(
            poses=[
                _pose(250_000, x=25.0),
                _pose(350_000, x=35.0),
            ]
        )
    )
    trajectories = {"agent-1": existing}

    merge_trajectory(trajectories, object_id="agent-1", trajectory=incoming)

    merged = trajectories["agent-1"]
    assert merged.timestamps_us.tolist() == [100_000, 200_000, 250_000, 350_000]
    assert merged.positions[:, 0].tolist() == pytest.approx([1.0, 2.0, 25.0, 35.0])


def test_vectorized_history_resampling_omits_out_of_range_dynamic_steps() -> None:
    trajectory = trajectory_from_grpc(
        common_pb2.Trajectory(
            poses=[
                _pose(100_000, x=1.0),
                _pose(200_000, x=2.0),
                _pose(300_000, x=3.0),
            ]
        )
    )
    timestamps_us = np.asarray(
        [0, 100_000, 150_000, 300_000, 400_000],
        dtype=np.uint64,
    )

    step_indices, positions, headings = _resample_trajectory_history(
        trajectory,
        timestamps_us,
        is_static=False,
    )

    assert step_indices.tolist() == [1, 2, 3]
    assert positions[:, 0].tolist() == pytest.approx([1.0, 1.5, 3.0])
    assert headings.tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_vectorized_history_resampling_preserves_static_fallback() -> None:
    trajectory = trajectory_from_grpc(
        common_pb2.Trajectory(
            poses=[
                _pose(100_000, x=1.0),
                _pose(200_000, x=2.0),
                _pose(300_000, x=3.0),
            ]
        )
    )
    timestamps_us = np.asarray(
        [0, 100_000, 150_000, 300_000, 400_000],
        dtype=np.uint64,
    )

    step_indices, positions, headings = _resample_trajectory_history(
        trajectory,
        timestamps_us,
        is_static=True,
    )

    assert step_indices.tolist() == [0, 1, 2, 3, 4]
    assert positions[:, 0].tolist() == pytest.approx([1.0, 1.0, 1.5, 3.0, 1.0])
    assert headings.tolist() == pytest.approx([0.0] * 5)


def _session_request(
    *,
    logged: list[traffic_pb2.ObjectTrajectory],
    handover_time_us: int = 1_500_000,
    session_uuid: str = "session-1",
    scene_id: str = DEFAULT_CLIP_ID,
) -> traffic_pb2.TrafficSessionRequest:
    return traffic_pb2.TrafficSessionRequest(
        session_uuid=session_uuid,
        scene_id=scene_id,
        random_seed=7,
        logged_object_trajectories=logged,
        handover_time_us=handover_time_us,
    )


def _simulate_request(
    time_query_us: int,
    *,
    session_uuid: str = "session-1",
    ego_update_end_us: int | None = None,
) -> traffic_pb2.TrafficRequest:
    return traffic_pb2.TrafficRequest(
        session_uuid=session_uuid,
        time_query_us=time_query_us,
        object_trajectory_updates=[
            _ego_update(time_query_us, end_us=ego_update_end_us)
        ],
    )


class RunningService:
    """A started gRPC service: a real client stub plus the servicer for asserts."""

    def __init__(self, stub: Any, servicer: CatkTrafficServicer) -> None:
        self.stub = stub
        self.servicer = servicer

    def session_state(self, session_uuid: str = "session-1") -> Any:
        return self.servicer._sessions[session_uuid]


class DirectContext:
    """Minimal ServicerContext for direct, socket-free service tests."""

    def __init__(self) -> None:
        self.code = grpc.StatusCode.OK
        self.details = ""

    def invocation_metadata(self) -> tuple[tuple[str, str], ...]:
        return scene_artifact_metadata(DEFAULT_CLIP_ID, _artifact_path(DEFAULT_CLIP_ID))

    def set_code(self, code: grpc.StatusCode) -> None:
        self.code = code

    def set_details(self, details: str) -> None:
        self.details = details


def _build_servicer(
    *,
    predictor: Any,
    env_data: dict[str, Any] | None = None,
    data_source_loader: Any | None = None,
) -> CatkTrafficServicer:
    """Construct a servicer with injected fakes, bypassing loader/model setup."""
    servicer = CatkTrafficServicer.__new__(CatkTrafficServicer)
    servicer._server = None
    servicer._registry_lock = threading.Lock()
    servicer._sessions = {}
    servicer._session_locks = {}
    servicer._service_version = "test-traffic-service"
    servicer._time_step_s = DT_US / 1e6
    servicer._dt_us = DT_US
    servicer._minimum_history_length = MIN_HISTORY
    servicer._prediction_steps = PREDICTION_STEPS
    servicer._loader_cfg = CatkLoaderConfig()
    servicer._load_data_source = data_source_loader or FakeDataSourceLoader()
    servicer._scene_adapter = FakeSceneAdapter(env_data or _make_env_data())
    servicer._catk_predictor = predictor
    return servicer


def _started_session_state() -> Any:
    servicer = _build_servicer(predictor=RecordingPredictor())
    context = DirectContext()
    servicer.start_session(
        _session_request(logged=[_ego_object(), _moving_object()]),
        context,
    )
    assert context.code == grpc.StatusCode.OK
    return servicer._sessions["session-1"]


def test_resampling_requires_static_object_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _started_session_state()
    monkeypatch.setattr(history_module, "agent_is_static_by_object_id", lambda _: {})

    with pytest.raises(KeyError) as exc_info:
        history_module.build_resampled_env_data(
            state,
            end_ts_us=1_500_000,
            history_steps=MIN_HISTORY,
            dt_us=DT_US,
        )
    assert exc_info.value.args == ("moving-1",)


def test_resampling_requires_object_index_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _started_session_state()
    monkeypatch.setattr(history_module, "agent_object_id_to_index", lambda _: {})

    with pytest.raises(KeyError) as exc_info:
        history_module.build_resampled_env_data(
            state,
            end_ts_us=1_500_000,
            history_steps=MIN_HISTORY,
            dt_us=DT_US,
        )
    assert exc_info.value.args == ("moving-1",)


@contextmanager
def _serve(
    predictor: Any | None = None,
    *,
    max_workers: int = 4,
    data_source_loader: Any | None = None,
    send_artifact_paths: bool = True,
) -> Iterator[RunningService]:
    servicer = _build_servicer(
        predictor=predictor or RecordingPredictor(),
        data_source_loader=data_source_loader,
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    traffic_pb2_grpc.add_TrafficServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("localhost:0")
    server.start()
    channel = grpc.insecure_channel(f"localhost:{port}")
    try:
        grpc.channel_ready_future(channel).result(timeout=5)
        if send_artifact_paths:
            channel = grpc.intercept_channel(channel, _ArtifactMetadataInterceptor())
        stub = traffic_pb2_grpc.TrafficServiceStub(channel)
        yield RunningService(stub, servicer)
    finally:
        channel.close()
        server.stop(0)


@pytest.fixture
def service() -> Iterator[RunningService]:
    with _serve() as running:
        yield running


def test_get_metadata_reports_service_version(
    service: RunningService,
) -> None:
    metadata = service.stub.get_metadata(common_pb2.Empty())
    assert metadata.version_id.version_id == "test-traffic-service"
    assert metadata.minimum_history_length_us == MIN_HISTORY * DT_US


def test_start_then_close_session_round_trips(service: RunningService) -> None:
    service.stub.start_session(_session_request(logged=[_ego_object()]))
    assert "session-1" in service.servicer._sessions

    service.stub.close_session(
        traffic_pb2.TrafficSessionCloseRequest(session_uuid="session-1")
    )
    assert "session-1" not in service.servicer._sessions
    assert "session-1" not in service.servicer._session_locks


def test_start_session_rejects_duplicate_uuid(service: RunningService) -> None:
    service.stub.start_session(_session_request(logged=[_ego_object()]))
    original_state = service.servicer._sessions["session-1"]
    original_lock = service.servicer._session_locks["session-1"]

    with pytest.raises(grpc.RpcError) as exc:
        service.stub.start_session(_session_request(logged=[_ego_object()]))

    assert exc.value.code() == grpc.StatusCode.ALREADY_EXISTS
    assert service.servicer._sessions["session-1"] is original_state
    assert service.servicer._session_locks["session-1"] is original_lock


def test_start_session_rejects_empty_uuid(service: RunningService) -> None:
    with pytest.raises(grpc.RpcError) as exc:
        service.stub.start_session(
            _session_request(logged=[_ego_object()], session_uuid="")
        )
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_close_unknown_session_returns_not_found(service: RunningService) -> None:
    with pytest.raises(grpc.RpcError) as exc:
        service.stub.close_session(
            traffic_pb2.TrafficSessionCloseRequest(session_uuid="ghost")
        )
    assert exc.value.code() == grpc.StatusCode.NOT_FOUND


def test_simulate_unknown_session_returns_not_found(service: RunningService) -> None:
    with pytest.raises(grpc.RpcError) as exc:
        service.stub.simulate(_simulate_request(1_500_000, session_uuid="ghost"))
    assert exc.value.code() == grpc.StatusCode.NOT_FOUND


def test_start_session_rejects_empty_scene_id(service: RunningService) -> None:
    with pytest.raises(grpc.RpcError) as exc:
        service.stub.start_session(
            _session_request(logged=[_ego_object()], scene_id="")
        )
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_start_session_rejects_no_logged_trajectories(
    service: RunningService,
) -> None:
    with pytest.raises(grpc.RpcError) as exc:
        service.stub.start_session(_session_request(logged=[]))
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_start_session_rejects_nonpositive_handover_time(
    service: RunningService,
) -> None:
    with pytest.raises(grpc.RpcError) as exc:
        service.stub.start_session(
            _session_request(
                logged=[_ego_object()],
                handover_time_us=0,
            )
        )
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "handover_time_us" in exc.value.details()


def test_start_session_requires_logged_ego_trajectory(
    service: RunningService,
) -> None:
    with pytest.raises(grpc.RpcError) as exc:
        service.stub.start_session(_session_request(logged=[_moving_object()]))
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "EGO" in exc.value.details()


def test_start_session_rejects_empty_logged_ego_trajectory(
    service: RunningService,
) -> None:
    empty_ego = traffic_pb2.ObjectTrajectory(
        object_id="EGO",
        aabb=common_pb2.AABB(size_x=4.5, size_y=2.0, size_z=1.7),
        trajectory=common_pb2.Trajectory(),
    )

    with pytest.raises(grpc.RpcError) as exc:
        service.stub.start_session(_session_request(logged=[empty_ego]))
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "EGO" in exc.value.details()


def test_start_session_unknown_scene_returns_not_found() -> None:
    with _serve(
        data_source_loader=FakeDataSourceLoader(["clipgt-known-scene"])
    ) as service:
        with pytest.raises(grpc.RpcError) as exc:
            service.stub.start_session(
                _session_request(
                    logged=[_ego_object()],
                    scene_id="clipgt-does-not-exist",
                )
            )
        assert exc.value.code() == grpc.StatusCode.NOT_FOUND


def test_start_session_without_artifact_path_returns_not_found() -> None:
    with _serve(send_artifact_paths=False) as service:
        with pytest.raises(grpc.RpcError) as exc:
            service.stub.start_session(_session_request(logged=[_ego_object()]))
        assert exc.value.code() == grpc.StatusCode.NOT_FOUND
        assert "x-nre-scene-url" in exc.value.details()


def test_load_data_source_rejects_artifact_of_another_clip() -> None:
    servicer = CatkTrafficServicer.__new__(CatkTrafficServicer)
    servicer._load_artifact = lambda artifact_path: SimpleNamespace(scene_id="clip-B")

    with pytest.raises(ValueError, match="holds clip clip-B, not clip-A"):
        servicer._load_data_source("clip-A", "/scenes/clip-B.usdz")


def test_simulate_inference_failure_returns_internal() -> None:
    with _serve(ExplodingPredictor()) as service:
        service.stub.start_session(_session_request(logged=[_ego_object()]))
        with pytest.raises(grpc.RpcError) as exc:
            service.stub.simulate(_simulate_request(2_000_000))
        assert exc.value.code() == grpc.StatusCode.INTERNAL


def test_simulate_missing_catk_predictions_returns_failed_precondition() -> None:
    with _serve(NoopPredictor()) as service:
        service.stub.start_session(_session_request(logged=[_ego_object()]))
        with pytest.raises(grpc.RpcError) as exc:
            service.stub.simulate(_simulate_request(2_000_000))
        assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        assert "No usable map geometry was found within 100 m" in exc.value.details()
        assert "CATK cannot produce predictions" in exc.value.details()


def test_first_simulate_accepts_initial_history_time(service: RunningService) -> None:
    service.stub.start_session(_session_request(logged=[_ego_object()]))
    initial_ts_us = service.session_state().current_ts_us
    assert initial_ts_us == 1_500_000

    service.stub.simulate(_simulate_request(initial_ts_us))
    assert service.session_state().env_data["env"]["curr_t"] == 15


def test_static_agent_with_one_pose_survives_model_simulate(
    service: RunningService,
) -> None:
    service.stub.start_session(
        _session_request(logged=[_ego_object(), _static_object()])
    )
    response = service.stub.simulate(_simulate_request(1_600_000))

    assert service.session_state().env_data["agents"]["valid_mask"][0, :17].all()
    assert response.object_trajectory_updates[0].object_id == "static-1"
    pose = response.object_trajectory_updates[0].trajectory.poses[0]
    assert pose.timestamp_us == 1_600_000
    assert pose.pose.vec.x == pytest.approx(10.0)
    assert pose.pose.vec.y == pytest.approx(1.0)


def test_dynamic_response_includes_available_prediction_horizon() -> None:
    with _serve(LinearPredictor()) as service:
        service.stub.start_session(
            _session_request(logged=[_ego_object(), _moving_object()])
        )
        response = service.stub.simulate(_simulate_request(1_600_000))

        assert len(response.object_trajectory_updates) == 1
        trajectory = response.object_trajectory_updates[0].trajectory
        expected_timestamps = [
            1_600_000 + offset * DT_US for offset in range(PREDICTION_STEPS)
        ]
        assert [pose.timestamp_us for pose in trajectory.poses] == expected_timestamps
        assert [pose.pose.vec.x for pose in trajectory.poses] == pytest.approx(
            [timestamp_us / 1_000_000 for timestamp_us in expected_timestamps]
        )


def test_logged_replay_does_not_extrapolate_past_track_end(
    service: RunningService,
) -> None:
    short_moving = traffic_pb2.ObjectTrajectory(
        object_id="moving-1",
        aabb=common_pb2.AABB(size_x=4.5, size_y=2.0, size_z=1.7),
        trajectory=common_pb2.Trajectory(
            poses=[_pose(0, x=10.0), _pose(100_000, x=11.0)]
        ),
        is_static=False,
    )
    service.stub.start_session(
        _session_request(
            logged=[_ego_object(), short_moving], handover_time_us=2_000_000
        )
    )
    response = service.stub.simulate(_simulate_request(1_600_000))
    assert list(response.object_trajectory_updates) == []


def test_logged_traffic_used_until_handover_then_model_runs() -> None:
    predictor = RecordingPredictor()
    with _serve(predictor) as service:
        service.stub.start_session(
            _session_request(
                logged=[_ego_object(), _moving_object()], handover_time_us=2_000_000
            )
        )

        before = service.stub.simulate(_simulate_request(1_600_000))
        assert predictor.calls == []
        assert before.object_trajectory_updates[0].object_id == "moving-1"
        pose = before.object_trajectory_updates[0].trajectory.poses[0]
        assert pose.pose.vec.x == pytest.approx(1.6)

        service.stub.simulate(_simulate_request(2_100_000))
        assert predictor.calls == [(PREDICTION_STEPS, MIN_HISTORY - 1)]


def test_off_grid_handover_uses_exact_anchor_for_catk() -> None:
    predictor = RecordingPredictor()
    with _serve(predictor) as service:
        service.stub.start_session(
            _session_request(
                logged=[_ego_object(), _moving_object()], handover_time_us=2_050_000
            )
        )
        state = service.session_state()

        service.stub.simulate(_simulate_request(2_060_000))
        assert predictor.calls == [(PREDICTION_STEPS, MIN_HISTORY - 1)]
        assert state.current_ts_us == 2_060_000
        assert state.env_data["env"]["sample_start_t_us"] == 550_000
        assert state.env_data["env"]["curr_t"] == MIN_HISTORY

        service.stub.simulate(_simulate_request(2_200_000))
        assert predictor.calls == [
            (PREDICTION_STEPS, MIN_HISTORY - 1),
            (PREDICTION_STEPS, MIN_HISTORY - 1),
        ]
        assert state.env_data["env"]["sample_start_t_us"] == 560_000
        assert state.env_data["env"]["curr_t"] == MIN_HISTORY + 1


def test_off_grid_request_keeps_query_time_as_session_time(
    service: RunningService,
) -> None:
    service.stub.start_session(_session_request(logged=[_ego_object()]))
    service.stub.simulate(_simulate_request(2_020_000, ego_update_end_us=2_100_000))

    state = service.session_state()
    assert state.env_data["env"]["curr_t"] == 21
    assert state.current_ts_us == 2_020_000
    assert state.env_data["ego"]["xyz"][21, 0].item() == pytest.approx(2.1)


def test_off_grid_request_accepts_single_ego_pose_at_query_time(
    service: RunningService,
) -> None:
    service.stub.start_session(_session_request(logged=[_ego_object()]))
    service.stub.simulate(_simulate_request(2_020_000))

    state = service.session_state()
    assert state.env_data["env"]["curr_t"] == 21
    assert state.current_ts_us == 2_020_000
    assert state.env_data["ego"]["xyz"][20, 0].item() == pytest.approx(2.0)
    assert state.env_data["ego"]["xyz"][21, 0].item() == pytest.approx(2.02)


def test_off_grid_response_is_interpolated_at_requested_time() -> None:
    with _serve(LinearPredictor()) as service:
        service.stub.start_session(
            _session_request(logged=[_ego_object(), _moving_object()])
        )
        response = service.stub.simulate(
            _simulate_request(2_020_000, ego_update_end_us=2_100_000)
        )

        assert len(response.object_trajectory_updates) == 1
        pose = response.object_trajectory_updates[0].trajectory.poses[0]
        assert pose.timestamp_us == 2_020_000
        assert pose.pose.vec.x == pytest.approx(2.02)


def test_consecutive_off_grid_requests_resample_from_latest_query_time() -> None:
    with _serve(LinearPredictor()) as service:
        service.stub.start_session(
            _session_request(logged=[_ego_object(), _moving_object()])
        )
        state = service.session_state()

        for query_ts_us in (2_020_000, 2_530_000, 3_040_000):
            previous_current_ts_us = state.current_ts_us
            assert previous_current_ts_us is not None
            ego_update_end_us = ((query_ts_us + DT_US - 1) // DT_US) * DT_US
            service.stub.simulate(
                _simulate_request(query_ts_us, ego_update_end_us=ego_update_end_us)
            )
            assert state.current_ts_us == query_ts_us
            assert state.env_data["env"]["sample_start_t_us"] == (
                previous_current_ts_us - ((MIN_HISTORY - 1) * DT_US)
            )

        assert state.current_ts_us == 3_040_000


def test_simulation_extends_current_sample_window() -> None:
    with _serve(LinearPredictor()) as service:
        service.stub.start_session(
            _session_request(logged=[_ego_object(), _moving_object()])
        )
        state = service.session_state()
        assert state.env_data["env"]["sample_start_t_us"] == 0

        service.stub.simulate(_simulate_request(2_500_000))

        assert state.env_data["env"]["curr_t"] == 25
        assert state.env_data["env"]["sample_start_t_us"] == 0
        assert state.env_data["agents"]["xyz"].shape[1] >= 26
        assert state.env_data["agents"]["xyz"][0, 25, 0].item() == pytest.approx(2.5)


def test_handover_resamples_logged_history_before_catk() -> None:
    with _serve(LinearPredictor()) as service:
        service.stub.start_session(
            _session_request(
                logged=[_ego_object(), _moving_object()], handover_time_us=2_000_000
            )
        )
        state = service.session_state()
        assert state.env_data["env"]["sample_start_t_us"] == 0
        assert state.env_data["env"]["curr_t"] == 15
        assert state.env_data["agents"]["xyz"].shape[1] == MIN_HISTORY

        service.stub.simulate(_simulate_request(2_100_000))

        assert state.env_data["env"]["sample_start_t_us"] == 500_000
        assert state.env_data["env"]["curr_t"] == MIN_HISTORY
        assert state.env_data["agents"]["xyz"][0, 15, 0].item() == pytest.approx(2.0)
        assert state.env_data["agents"]["xyz"][0, 16, 0].item() == pytest.approx(2.1)


def test_request_within_fixed_horizon_uses_configured_prediction_steps() -> None:
    predictor = RecordingPredictor()
    with _serve(predictor) as service:
        service.stub.start_session(_session_request(logged=[_ego_object()]))
        service.stub.simulate(_simulate_request(2_300_000))

        assert len(predictor.calls) == 1
        assert predictor.calls[0] == (PREDICTION_STEPS, 15)
        assert service.session_state().env_data["env"]["curr_t"] == 23


def test_request_beyond_fixed_prediction_horizon_is_invalid() -> None:
    predictor = RecordingPredictor()
    with _serve(predictor) as service:
        service.stub.start_session(_session_request(logged=[_ego_object()]))

        with pytest.raises(grpc.RpcError) as exc_info:
            service.stub.simulate(_simulate_request(3_100_000))

        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "requires 16 future steps" in exc_info.value.details()
        assert "configured for 15 prediction steps" in exc_info.value.details()
        assert predictor.calls == []


def test_concurrent_simulate_for_same_session_is_serialized() -> None:
    predictor = BlockingPredictor()
    with _serve(predictor, max_workers=4) as service:
        service.stub.start_session(_session_request(logged=[_ego_object()]))

        errors: list[BaseException] = []

        def call(timestamp_us: int) -> None:
            try:
                service.stub.simulate(_simulate_request(timestamp_us))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        first = threading.Thread(target=call, args=(2_000_000,))
        second = threading.Thread(target=call, args=(2_100_000,))

        first.start()
        assert predictor.first_started.wait(timeout=2.0)
        second.start()
        assert not predictor.second_started.wait(timeout=0.3)

        predictor.release_first.set()
        first.join(timeout=3.0)
        second.join(timeout=3.0)

        assert not first.is_alive() and not second.is_alive()
        assert errors == []
        assert predictor.calls == [
            (PREDICTION_STEPS, 15),
            (PREDICTION_STEPS, 15),
        ]
        assert service.session_state().current_ts_us == 2_100_000


def test_concurrent_simulate_for_different_sessions_reaches_predictor() -> None:
    predictor = BlockingPredictor()
    with _serve(predictor, max_workers=4) as service:
        service.stub.start_session(
            _session_request(logged=[_ego_object()], session_uuid="session-1")
        )
        service.stub.start_session(
            _session_request(logged=[_ego_object()], session_uuid="session-2")
        )

        errors: list[BaseException] = []

        def call(session_uuid: str) -> None:
            try:
                service.stub.simulate(
                    _simulate_request(2_000_000, session_uuid=session_uuid)
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        first = threading.Thread(target=call, args=("session-1",))
        second = threading.Thread(target=call, args=("session-2",))

        first.start()
        assert predictor.first_started.wait(timeout=2.0)
        second.start()
        assert predictor.second_started.wait(timeout=2.0)

        predictor.release_first.set()
        first.join(timeout=3.0)
        second.join(timeout=3.0)

        assert not first.is_alive() and not second.is_alive()
        assert errors == []
        assert predictor.calls == [
            (PREDICTION_STEPS, 15),
            (PREDICTION_STEPS, 15),
        ]
        assert service.session_state("session-1").current_ts_us == 2_000_000
        assert service.session_state("session-2").current_ts_us == 2_000_000
