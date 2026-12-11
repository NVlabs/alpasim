# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import asyncio
import errno
import gc
import socket
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from alpasim_grpc.v0 import runtime_pb2
from alpasim_grpc.v0.common_pb2 import PoseAtTime, Trajectory, VersionId
from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_runtime.address_pool import AddressPool
from alpasim_runtime.config import RendererConfig, RendererKind
from alpasim_runtime.daemon.engine import (
    DaemonEngine,
    InvalidRequestError,
    build_simulation_return,
)
from alpasim_runtime.daemon.scheduler import DaemonUnavailableError
from alpasim_runtime.data_source_loader import (
    DataSourceLoader,
    _build_artifact_data_source_provider,
)
from alpasim_runtime.telemetry.telemetry_context import TelemetryContext
from alpasim_runtime.worker.ipc import JobResult
from alpasim_utils.types import T0_AUTO, ClipDataSource, Scene, scene_to_proto

from eval.data import AggregationType, MetricReturn
from eval.scenario_evaluator import ScenarioEvalResult


def _rollout_spec(scene: Scene, nr_rollouts: int = 1) -> runtime_pb2.RolloutSpec:
    return runtime_pb2.RolloutSpec(scene=scene_to_proto(scene), nr_rollouts=nr_rollouts)


def _install_scene(
    engine: DaemonEngine,
    clip_id: str,
    policy_start_us: int | Literal["AUTO"] = T0_AUTO,
) -> Scene:
    scene = Scene(ClipDataSource(clip_id, f"uuid-for-{clip_id}"), policy_start_us)

    def resolve(requested: Scene) -> Scene:
        if requested != scene:
            raise KeyError(requested.scene_key)
        return scene

    engine._scene_registry = SimpleNamespace(resolve=resolve)
    return scene


def _make_config() -> SimpleNamespace:
    return SimpleNamespace(
        user=SimpleNamespace(
            nr_workers=1,
            eval_processes=1,
            renderer=RendererConfig(kind=RendererKind.sensorsim),
            driver_image_transport_profile="",
            smooth_trajectories=True,
            scenes=[
                SimpleNamespace(
                    source=SimpleNamespace(
                        clip_id="clipgt-a",
                        usdz_uuid="uuid-a",
                    ),
                    policy_start_us=T0_AUTO,
                )
            ],
            endpoints=SimpleNamespace(startup_timeout_s=1),
            clip_affine_dispatch=SimpleNamespace(
                enabled=False,
                cache_refresh_interval_s=5.0,
                max_renderers_per_clip=2,
                max_clips_per_renderer=None,
            ),
            max_rollout_retries=2,
        ),
        network=SimpleNamespace(),
    )


def _write_usdz_metadata(path: Path) -> None:
    metadata = {
        "scene_id": "clipgt-a",
        "version_string": "nre-1",
        "training_date": "2024-11-11",
        "dataset_hash": "hash-a",
        "uuid": "uuid-a",
        "is_resumable": False,
        "sensors": {
            "camera_ids": ["camera_front", "camera_left"],
            "lidar_ids": ["lidar_top"],
        },
        "logger": {
            "name": "wandb",
            "run_id": "run-a",
            "run_url": "https://example.invalid/run-a",
        },
        "time_range": {
            "start": 1648604351509172,
            "end": 1648604371509172,
        },
        "training_step_outputs": {
            "psnr": 28.9,
        },
    }
    with zipfile.ZipFile(path, "w") as zip_file:
        zip_file.writestr("metadata.yaml", yaml.safe_dump(metadata))


@pytest.mark.asyncio
async def test_engine_get_runtime_info_reports_capacity_scenes_and_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _make_failing_artifact_loader(*args, **kwargs):
        del args, kwargs

        def _load_artifact(artifact_path: str):
            pytest.fail(
                "get_runtime_info should not load artifacts through the runtime cache"
            )

        return _load_artifact

    monkeypatch.setattr(
        "alpasim_runtime.data_source_loader.make_artifact_loader",
        _make_failing_artifact_loader,
    )
    artifact_path = tmp_path / "scene.usdz"
    _write_usdz_metadata(artifact_path)
    data_source_loader = DataSourceLoader(
        _build_artifact_data_source_provider(
            user_config=SimpleNamespace(smooth_trajectories=True),
            usdz_provider_config=SimpleNamespace(
                data_dir=str(artifact_path),
                artifact_cache_size=None,
            ),
        )
    )
    log_dir = tmp_path / "log"
    log_dir.mkdir()
    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir=str(log_dir),
    )
    engine._started = True
    engine._version_ids = _version_ids()
    engine._runtime_context = SimpleNamespace(
        max_in_flight=2,
        nav_routes=None,
        config=SimpleNamespace(
            user=SimpleNamespace(
                nr_workers=3,
                renderer=RendererConfig(kind=RendererKind.sensorsim),
            ),
        ),
        pools={
            "driver": AddressPool(["driver-a:50051"], n_concurrent=2, skip=False),
            "renderer": AddressPool([], n_concurrent=0, skip=True),
        },
        data_source_loader=data_source_loader,
        scene_registry=SimpleNamespace(
            scenes=[
                Scene(ClipDataSource("clipgt-a", "uuid-a"), T0_AUTO),
                Scene(ClipDataSource("clipgt-a", "uuid-a"), 3_000_000),
            ]
        ),
    )

    info = await engine.get_runtime_info()

    assert info.max_supported_concurrent_rollouts == 2
    assert info.nr_workers == 3
    assert info.renderer_type == "sensorsim"
    assert info.runtime_version.version_id == "runtime"
    assert info.video_model_version.version_id == "video-model"
    assert info.scenes[0].metadata.camera_ids == [
        "camera_front",
        "camera_left",
    ]
    assert info.scenes[0].metadata.start_time_us == 1648604351509172
    assert [
        (scene.source.clip.clip_id, scene.HasField("policy_start_us"))
        for scene in info.scenes
    ] == [
        ("clipgt-a", False),
        ("clipgt-a", True),
    ]
    assert info.scenes[1].policy_start_us == 3_000_000
    assert [scene.source.clip.usdz_uuid for scene in info.scenes] == [
        "uuid-a",
        "uuid-a",
    ]
    capacities = {
        capacity.service_name: capacity for capacity in info.service_capacities
    }
    assert capacities["driver"].total_capacity == 2
    assert capacities["driver"].skipped is False
    assert capacities["renderer"].total_capacity == 0
    assert capacities["renderer"].skipped is True


@pytest.mark.asyncio
async def test_engine_startup_gathers_versions_and_validates_scenes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config()
    version_ids = _version_ids()
    eval_config = MagicMock()
    worker_runtime = SimpleNamespace(wait_until_ready=AsyncMock(), stop=AsyncMock())

    class _FakeScheduler:
        def __init__(self, *, runtime, **kwargs) -> None:
            assert runtime is worker_runtime
            runtime.wait_until_ready.assert_awaited_once_with(1)
            assert kwargs["max_rollout_retries"] == 2
            assert kwargs["rollouts_dir"] == "/tmp/log/rollouts"

        async def shutdown(self, *, reason: str) -> None:
            del reason

    def _fake_start_worker_runtime(*args, **kwargs):
        del args, kwargs
        return worker_runtime

    async def _fake_build_runtime_context(*args, **kwargs):
        del args
        assert kwargs["validate_config_scenes"] is True
        return SimpleNamespace(
            config=config,
            eval_config=eval_config,
            version_ids=version_ids,
            data_source_loader=MagicMock(),
            scene_registry=MagicMock(),
            pools={"driver": AddressPool(["driver-a:50051"], 1, skip=False)},
            max_in_flight=1,
            ego_mask_overrides=None,
            nav_routes=None,
        )

    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.build_runtime_context",
        _fake_build_runtime_context,
    )
    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.compute_num_consumers_per_worker",
        lambda **_: 1,
    )
    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.start_worker_runtime", _fake_start_worker_runtime
    )
    monkeypatch.setattr("alpasim_runtime.daemon.engine.DaemonScheduler", _FakeScheduler)
    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )

    await engine.startup()
    assert engine.version_ids is version_ids
    await engine.shutdown()


@pytest.mark.asyncio
async def test_engine_startup_skips_config_scene_validation_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config()
    version_ids = _version_ids()
    eval_config = MagicMock()
    worker_runtime = SimpleNamespace(wait_until_ready=AsyncMock(), stop=AsyncMock())

    class _FakeScheduler:
        def __init__(self, *, runtime, **kwargs) -> None:
            assert runtime is worker_runtime

        async def shutdown(self, *, reason: str) -> None:
            del reason

    def _fake_start_worker_runtime(*args, **kwargs):
        del args, kwargs
        return worker_runtime

    async def _fake_build_runtime_context(*args, **kwargs):
        del args
        assert kwargs["validate_config_scenes"] is False
        return SimpleNamespace(
            config=config,
            eval_config=eval_config,
            version_ids=version_ids,
            data_source_loader=MagicMock(),
            scene_registry=MagicMock(),
            pools={"driver": AddressPool(["driver-a:50051"], 1, skip=False)},
            max_in_flight=1,
            ego_mask_overrides=None,
            nav_routes=None,
        )

    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.build_runtime_context",
        _fake_build_runtime_context,
    )
    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.compute_num_consumers_per_worker",
        lambda **_: 1,
    )
    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.start_worker_runtime", _fake_start_worker_runtime
    )
    monkeypatch.setattr("alpasim_runtime.daemon.engine.DaemonScheduler", _FakeScheduler)
    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
        validate_config_scenes=False,
    )

    await engine.startup()
    await engine.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("crash_at", ["bind", "ready", "warm_start"])
async def test_engine_startup_refuses_worker_crashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, crash_at: str
) -> None:
    config = _make_config()
    config.user.clip_affine_dispatch.enabled = crash_at == "warm_start"
    startup_error = RuntimeError("Worker failed after signaling ready")
    fail_worker = asyncio.Event()
    worker_exiting = asyncio.Event()

    async def worker(args) -> None:
        if crash_at != "bind":
            args.ready_event.set()
            if crash_at == "warm_start":
                await fail_worker.wait()
                worker_exiting.set()
            raise startup_error
        async with TelemetryContext(port=args.telemetry_port, worker_id=args.worker_id):
            pytest.fail("Worker metrics must not start on the occupied port")

    async def warm_start() -> None:
        fail_worker.set()
        await worker_exiting.wait()

    with socket.socket() as occupied:
        occupied.bind(("0.0.0.0", 0))
        config.user.prometheus = SimpleNamespace(
            worker_ports=[occupied.getsockname()[1]]
        )
        monkeypatch.setattr(
            "alpasim_runtime.daemon.engine.build_runtime_context",
            AsyncMock(
                return_value=SimpleNamespace(
                    config=config,
                    eval_config=MagicMock(),
                    version_ids=_version_ids(),
                    data_source_loader=MagicMock(),
                    scene_registry=MagicMock(),
                    pools={},
                    max_in_flight=1,
                    ego_mask_overrides=None,
                    nav_routes=None,
                )
            ),
        )
        monkeypatch.setattr("alpasim_runtime.worker.runtime.worker_async_main", worker)
        scheduler = MagicMock()
        scheduler.return_value.warm_start = AsyncMock(side_effect=warm_start)
        scheduler.return_value.shutdown = AsyncMock()
        monkeypatch.setattr("alpasim_runtime.daemon.engine.DaemonScheduler", scheduler)
        engine = DaemonEngine(
            user_config="u.yaml",
            network_config="n.yaml",
            eval_config="e.yaml",
            log_dir=str(tmp_path),
        )

        with pytest.raises(RuntimeError, match=r"Inline worker crashed\.") as exc_info:
            await engine.startup()

    if crash_at != "bind":
        assert exc_info.value.__cause__ is startup_error
    else:
        assert isinstance(exc_info.value.__cause__, OSError)
        assert exc_info.value.__cause__.errno == errno.EADDRINUSE
    if crash_at == "warm_start":
        scheduler.return_value.shutdown.assert_awaited_once()
    else:
        scheduler.assert_not_called()
    with pytest.raises(DaemonUnavailableError, match="daemon is not started"):
        await engine.get_runtime_info()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shutdown_fails, stop_fails, cancelled",
    [
        pytest.param(False, False, False, id="warm-up-off"),
        pytest.param(True, False, False, id="shutdown-fails"),
        pytest.param(False, True, False, id="stop-fails"),
        pytest.param(True, True, True, id="cancelled-with-cleanup-failures"),
    ],
)
async def test_engine_rechecks_workers_without_warm_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    shutdown_fails: bool,
    stop_fails: bool,
    cancelled: bool,
) -> None:
    startup_error = (
        asyncio.CancelledError()
        if cancelled
        else RuntimeError("Worker crashed after readiness")
    )
    shutdown_error = (
        RuntimeError("Scheduler shutdown failed") if shutdown_fails else None
    )
    stop_error = RuntimeError("Worker stop failed") if stop_fails else None
    worker_runtime = SimpleNamespace(
        wait_until_ready=AsyncMock(), stop=AsyncMock(side_effect=stop_error)
    )
    scheduler = SimpleNamespace(
        warm_start=AsyncMock(), shutdown=AsyncMock(side_effect=shutdown_error)
    )

    def make_scheduler(**_):
        worker_runtime.wait_until_ready.assert_awaited_once_with(1)
        worker_runtime.wait_until_ready.side_effect = startup_error
        return scheduler

    context = SimpleNamespace(
        config=_make_config(),
        eval_config=None,
        version_ids=_version_ids(),
        data_source_loader=SimpleNamespace(artifact_paths={}),
        scene_registry=None,
        pools={},
        max_in_flight=1,
        ego_mask_overrides=None,
        nav_routes=None,
    )
    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.build_runtime_context",
        AsyncMock(return_value=context),
    )
    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.start_worker_runtime", lambda **_: worker_runtime
    )
    monkeypatch.setattr("alpasim_runtime.daemon.engine.DaemonScheduler", make_scheduler)
    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir=str(tmp_path),
    )

    with pytest.raises(type(startup_error)) as raised:
        await engine.startup()

    worker_runtime.stop.assert_awaited_once()
    scheduler.shutdown.assert_awaited_once_with(reason="startup failed")
    assert raised.value is startup_error
    assert [
        record.exc_info[1]
        for record in caplog.records
        if record.name == "alpasim_runtime.daemon.engine" and record.exc_info
    ] == [error for error in (shutdown_error, stop_error) if error is not None]
    scheduler.warm_start.assert_not_awaited()
    with pytest.raises(DaemonUnavailableError, match="daemon is not started"):
        await engine.get_runtime_info()


@pytest.mark.asyncio
async def test_engine_simulate_submits_without_global_request_lock() -> None:
    entered_wait = asyncio.Event()
    release_wait = asyncio.Event()
    submitted_request_ids: list[str] = []

    class _FakeScheduler:
        async def submit_request(
            self, request_id: str, jobs, *, driver_pool=None
        ) -> None:
            del jobs, driver_pool
            submitted_request_ids.append(request_id)

        async def wait_request(self, request_id: str):
            entered_wait.set()
            await release_wait.wait()
            del request_id
            return []

    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    mock_data_source_loader = MagicMock()
    mock_data_source_loader.get_data_source.return_value = MagicMock()
    engine._data_source_loader = mock_data_source_loader
    scene = _install_scene(engine, "clipgt-a")
    engine._version_ids = RolloutMetadata.VersionIds(
        runtime_version=VersionId(version_id="runtime", git_hash="a"),
        sensorsim_version=VersionId(version_id="sensorsim", git_hash="b"),
        physics_version=VersionId(version_id="physics", git_hash="c"),
        egodriver_version=VersionId(version_id="driver", git_hash="d"),
        traffic_version=VersionId(version_id="traffic", git_hash="e"),
    )
    engine._scheduler = _FakeScheduler()

    request = runtime_pb2.SimulationRequest(rollout_specs=[_rollout_spec(scene)])

    first = asyncio.create_task(engine.simulate(request))
    await entered_wait.wait()

    second = asyncio.create_task(engine.simulate(request))
    await asyncio.sleep(0)

    assert len(submitted_request_ids) == 2

    release_wait.set()
    await asyncio.gather(first, second)


@pytest.mark.asyncio
async def test_engine_simulate_passes_driver_pool_when_request_has_available_drivers() -> (
    None
):
    """When SimulationRequest has available_drivers, engine creates a driver pool override."""
    captured_driver_pool: list[AddressPool | None] = []

    class _CapturingScheduler:
        async def submit_request(self, request_id, jobs, *, driver_pool=None):
            captured_driver_pool.append(driver_pool)

        async def wait_request(self, request_id):
            return []

    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    mock_data_source_loader = MagicMock()
    mock_data_source_loader.get_data_source.return_value = MagicMock()
    engine._data_source_loader = mock_data_source_loader
    scene = _install_scene(engine, "clipgt-a")
    engine._version_ids = RolloutMetadata.VersionIds(
        runtime_version=VersionId(version_id="runtime", git_hash="a"),
        sensorsim_version=VersionId(version_id="sensorsim", git_hash="b"),
        physics_version=VersionId(version_id="physics", git_hash="c"),
        egodriver_version=VersionId(version_id="driver", git_hash="d"),
        traffic_version=VersionId(version_id="traffic", git_hash="e"),
    )
    engine._scheduler = _CapturingScheduler()

    request = runtime_pb2.SimulationRequest(
        available_drivers=[
            runtime_pb2.SimulationRequest.DriverAddress(
                ip="10.0.0.1",
                port=50051,
            ),
        ],
        rollout_specs=[_rollout_spec(scene)],
        n_concurrent_per_driver=2,
    )

    await engine.simulate(request)

    assert len(captured_driver_pool) == 1
    pool = captured_driver_pool[0]
    assert pool is not None
    # 1 address * 2 concurrent = 2 total capacity
    assert pool.total_capacity == 2
    assert pool.skip is False


@pytest.mark.asyncio
async def test_engine_simulate_rejects_unknown_scene_address() -> None:
    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    engine._data_source_loader = SimpleNamespace(has_data_source=lambda _: True)
    engine._scene_registry = SimpleNamespace(
        resolve=lambda scene: (_ for _ in ()).throw(KeyError(scene.scene_key))
    )

    request = runtime_pb2.SimulationRequest(
        rollout_specs=[
            _rollout_spec(Scene(ClipDataSource("clipgt-a", "uuid-a"), T0_AUTO))
        ]
    )

    with pytest.raises(InvalidRequestError, match="clipgt-a"):
        await engine.simulate(request)


def _fork_request() -> tuple[runtime_pb2.SimulationRequest, Trajectory]:
    ego_history = Trajectory(
        poses=[PoseAtTime(timestamp_us=1_900_000), PoseAtTime(timestamp_us=2_000_000)]
    )
    request = runtime_pb2.SimulationRequest(
        rollout_specs=[
            runtime_pb2.RolloutSpec(
                scene=scene_to_proto(
                    Scene(ClipDataSource("clipgt-a", "uuid-a"), 2_000_000)
                ),
                nr_rollouts=1,
                ego_history=ego_history,
            )
        ]
    )
    return request, ego_history


def _started_engine_with_traffic_service(*, submitted_jobs: list) -> DaemonEngine:
    class _CapturingScheduler:
        async def submit_request(self, request_id, jobs, *, driver_pool=None):
            submitted_jobs.extend(jobs)

        async def wait_request(self, request_id):
            return []

    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    engine._renderer_kind = RendererKind.sensorsim
    engine._runtime_context = SimpleNamespace(
        pools={
            "trafficsim": AddressPool(["127.0.0.1:6200"], n_concurrent=1, skip=False)
        },
    )
    engine._scene_registry = SimpleNamespace(resolve_fork=lambda requested: requested)
    engine._version_ids = RolloutMetadata.VersionIds(
        runtime_version=VersionId(version_id="runtime", git_hash="a"),
        sensorsim_version=VersionId(version_id="sensorsim", git_hash="b"),
        physics_version=VersionId(version_id="physics", git_hash="c"),
        egodriver_version=VersionId(version_id="driver", git_hash="d"),
        traffic_version=VersionId(version_id="traffic", git_hash="e"),
    )
    engine._scheduler = _CapturingScheduler()
    return engine


@pytest.mark.asyncio
async def test_engine_simulate_accepts_fork_under_a_traffic_service() -> None:
    """A fork carrying ego_history is submitted while a traffic service runs."""
    submitted_jobs: list = []
    engine = _started_engine_with_traffic_service(submitted_jobs=submitted_jobs)
    request, ego_history = _fork_request()

    await engine.simulate(request)

    assert [job.ego_history_bytes for job in submitted_jobs] == [
        ego_history.SerializeToString()
    ]


@pytest.mark.asyncio
async def test_engine_simulate_no_driver_pool_when_request_has_no_available_drivers() -> (
    None
):
    """When SimulationRequest has no available_drivers, driver_pool should be None."""
    captured_driver_pool: list[AddressPool | None] = []

    class _CapturingScheduler:
        async def submit_request(self, request_id, jobs, *, driver_pool=None):
            captured_driver_pool.append(driver_pool)

        async def wait_request(self, request_id):
            return []

    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    mock_data_source_loader = MagicMock()
    mock_data_source_loader.get_data_source.return_value = MagicMock()
    engine._data_source_loader = mock_data_source_loader
    scene = _install_scene(engine, "clipgt-a")
    engine._version_ids = RolloutMetadata.VersionIds(
        runtime_version=VersionId(version_id="runtime", git_hash="a"),
        sensorsim_version=VersionId(version_id="sensorsim", git_hash="b"),
        physics_version=VersionId(version_id="physics", git_hash="c"),
        egodriver_version=VersionId(version_id="driver", git_hash="d"),
        traffic_version=VersionId(version_id="traffic", git_hash="e"),
    )
    engine._scheduler = _CapturingScheduler()

    request = runtime_pb2.SimulationRequest(
        rollout_specs=[_rollout_spec(scene)],
    )

    await engine.simulate(request)

    assert len(captured_driver_pool) == 1
    assert captured_driver_pool[0] is None


@pytest.mark.asyncio
async def test_engine_prefetch_clip_coalesces_duplicate_requests(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Concurrent requests for one clip share a single NRE backend load."""
    load_started = asyncio.Event()
    release_load = asyncio.Event()
    prefetch_calls: list[tuple[str, str, str]] = []

    async def _prefetch_clip(address: str, clip_id: str, artifact_path: str) -> None:
        prefetch_calls.append((address, clip_id, artifact_path))
        load_started.set()
        await release_load.wait()

    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    engine._data_source_loader = MagicMock()
    engine._data_source_loader.has_data_source.return_value = True
    engine._data_source_loader.artifact_path.return_value = "/scenes/clip-A.usdz"
    clip_id = "clip-A"
    engine._runtime_context = SimpleNamespace(
        config=SimpleNamespace(
            user=SimpleNamespace(renderer=RendererConfig(kind=RendererKind.sensorsim))
        ),
        pools={"renderer": AddressPool(["nre.local:50052"], 4, skip=False)},
    )
    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.prefetch_nre_clip", _prefetch_clip
    )

    with caplog.at_level("INFO"):
        first = asyncio.create_task(engine.prefetch_clip(clip_id))
        await load_started.wait()
        second = asyncio.create_task(engine.prefetch_clip(clip_id))
        await asyncio.sleep(0)
        release_load.set()
        await asyncio.gather(first, second)

    assert prefetch_calls == [("nre.local:50052", clip_id, "/scenes/clip-A.usdz")]
    assert "coalesced" in caplog.text


@pytest.mark.asyncio
async def test_engine_prefetch_clip_requires_one_renderer_address() -> None:
    """Prefetch rejects ambiguous multi-renderer routing."""
    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    engine._data_source_loader = MagicMock()
    engine._data_source_loader.has_data_source.return_value = True
    engine._data_source_loader.artifact_path.return_value = "/scenes/clip-A.usdz"
    clip_id = "clip-A"
    engine._runtime_context = SimpleNamespace(
        config=SimpleNamespace(
            user=SimpleNamespace(renderer=RendererConfig(kind=RendererKind.sensorsim))
        ),
        pools={
            "renderer": AddressPool(
                ["nre-0.local:50052", "nre-1.local:50052"], 4, skip=False
            )
        },
    )

    with pytest.raises(ValueError, match="exactly one renderer address"):
        await engine.prefetch_clip(clip_id)


@pytest.mark.asyncio
async def test_engine_shutdown_rejects_new_clip_prefetches(tmp_path: Path) -> None:
    """Shutdown stops admitting prefetches before awaiting component cleanup."""
    shutdown_started = asyncio.Event()
    release_shutdown = asyncio.Event()

    async def _shutdown(*, reason: str) -> None:
        del reason
        shutdown_started.set()
        await release_shutdown.wait()

    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir=str(tmp_path / "log"),
    )
    engine._started = True
    engine._scheduler = SimpleNamespace(shutdown=_shutdown)
    engine._worker_runtime = SimpleNamespace(stop=AsyncMock())

    shutdown = asyncio.create_task(engine.shutdown())
    await shutdown_started.wait()

    with pytest.raises(DaemonUnavailableError, match="daemon is shutting down"):
        await engine.prefetch_clip("clip-A")

    release_shutdown.set()
    await shutdown


@pytest.mark.asyncio
async def test_engine_shutdown_stops_worker_when_scheduler_shutdown_fails() -> None:
    """Worker cleanup and reference cleanup still run after scheduler failures."""
    worker_runtime = SimpleNamespace(stop=AsyncMock())
    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    engine._runtime_context = SimpleNamespace()
    engine._data_source_loader = MagicMock()
    engine._scheduler = SimpleNamespace(
        shutdown=AsyncMock(side_effect=RuntimeError("scheduler failed"))
    )
    engine._worker_runtime = worker_runtime

    with pytest.raises(RuntimeError, match="scheduler failed"):
        await engine.shutdown()

    worker_runtime.stop.assert_awaited_once()
    assert engine._scheduler is None
    assert engine._worker_runtime is None
    assert engine._runtime_context is None
    assert engine._data_source_loader is None
    assert engine._started is False
    assert engine._shutting_down is False
    await engine.shutdown()


@pytest.mark.asyncio
async def test_engine_prefetch_retrieves_failure_after_waiter_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shielded warmup failure is observed even if the last waiter was canceled."""
    load_started = asyncio.Event()
    release_load = asyncio.Event()
    loop = asyncio.get_running_loop()
    unhandled_contexts: list[dict] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: unhandled_contexts.append(context))

    async def _prefetch_clip(address: str, clip_id: str, artifact_path: str) -> None:
        del address, clip_id, artifact_path
        load_started.set()
        await release_load.wait()
        raise RuntimeError("prefetch failed")

    engine = DaemonEngine(
        user_config="u.yaml",
        network_config="n.yaml",
        eval_config="e.yaml",
        log_dir="/tmp/log",
    )
    engine._started = True
    engine._data_source_loader = MagicMock()
    engine._data_source_loader.has_data_source.return_value = True
    clip_id = "clip-A"
    engine._runtime_context = SimpleNamespace(
        config=SimpleNamespace(
            user=SimpleNamespace(renderer=RendererConfig(kind=RendererKind.sensorsim))
        ),
        pools={"renderer": AddressPool(["nre.local:50052"], 4, skip=False)},
    )
    monkeypatch.setattr(
        "alpasim_runtime.daemon.engine.prefetch_nre_clip", _prefetch_clip
    )

    try:
        waiter = asyncio.create_task(engine.prefetch_clip(clip_id))
        await load_started.wait()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        release_load.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert unhandled_contexts == []


# ---------------------------------------------------------------------------
# build_simulation_return tests
# ---------------------------------------------------------------------------


def _version_ids() -> RolloutMetadata.VersionIds:
    return RolloutMetadata.VersionIds(
        runtime_version=VersionId(version_id="runtime", git_hash="a"),
        sensorsim_version=VersionId(version_id="sensorsim", git_hash="b"),
        physics_version=VersionId(version_id="physics", git_hash="c"),
        egodriver_version=VersionId(version_id="driver", git_hash="d"),
        traffic_version=VersionId(version_id="traffic", git_hash="e"),
        video_model_version=VersionId(version_id="video-model", git_hash="f"),
    )


def _make_eval_result() -> ScenarioEvalResult:
    return ScenarioEvalResult(
        timestep_metrics=[
            MetricReturn(
                name="collision_any",
                timestamps_us=[1000, 2000, 3000],
                values=[0.0, 1.0, 0.0],
                valid=[True, True, True],
                time_aggregation=AggregationType.MAX,
            ),
            MetricReturn(
                name="offroad",
                timestamps_us=[1000, 2000],
                values=[False, True],
                valid=[True, True],
                time_aggregation=AggregationType.MEAN,
            ),
        ],
        aggregated_metrics={"collision_any": 1.0, "offroad": 0.5},
    )


def test_build_simulation_return_without_eval_results() -> None:
    request = runtime_pb2.SimulationRequest(
        rollout_specs=[
            _rollout_spec(Scene(ClipDataSource("clipgt-s1", "artifact-uuid"), T0_AUTO))
        ]
    )
    result = JobResult(
        request_id="r1",
        job_id="j1",
        rollout_spec_index=0,
        success=True,
        error=None,
        error_traceback=None,
        rollout_uuid="uuid-1",
        eval_result=None,
    )

    ret = build_simulation_return(
        request=request, version_ids=_version_ids(), results=[result]
    )

    assert ret.video_model_version.version_id == "video-model"
    assert len(ret.rollout_returns) == 1
    rr = ret.rollout_returns[0]
    assert rr.success is True
    assert rr.rollout_uuid == "uuid-1"
    assert len(rr.timestep_metrics) == 0
    assert dict(rr.aggregated_metrics) == {}


@pytest.mark.parametrize("requested_policy_start_us", [T0_AUTO, 0])
def test_build_simulation_return_preserves_requested_policy_start(
    requested_policy_start_us: int | Literal["AUTO"],
) -> None:
    scene = Scene(
        ClipDataSource("clipgt-s1", "artifact-uuid"), requested_policy_start_us
    )
    rollout_spec = _rollout_spec(scene)
    request = runtime_pb2.SimulationRequest(rollout_specs=[rollout_spec])
    result = JobResult(
        request_id="r1",
        job_id="j1",
        rollout_spec_index=0,
        success=True,
        error=None,
        error_traceback=None,
        rollout_uuid="uuid-1",
    )

    [rollout_return] = build_simulation_return(
        request=request,
        version_ids=_version_ids(),
        results=[result],
    ).rollout_returns

    assert rollout_return.rollout_spec.scene.HasField("policy_start_us") == (
        requested_policy_start_us != T0_AUTO
    )
    assert rollout_return.rollout_spec.scene.source.clip.clip_id == "clipgt-s1"


def test_build_simulation_return_with_eval_results() -> None:
    request = runtime_pb2.SimulationRequest(
        rollout_specs=[
            _rollout_spec(Scene(ClipDataSource("clipgt-s1", "artifact-uuid"), T0_AUTO))
        ]
    )
    eval_result = _make_eval_result()
    result = JobResult(
        request_id="r1",
        job_id="j1",
        rollout_spec_index=0,
        success=True,
        error=None,
        error_traceback=None,
        rollout_uuid="uuid-1",
        eval_result=eval_result,
    )

    ret = build_simulation_return(
        request=request, version_ids=_version_ids(), results=[result]
    )

    assert len(ret.rollout_returns) == 1
    rr = ret.rollout_returns[0]

    # Aggregated metrics
    assert dict(rr.aggregated_metrics) == {"collision_any": 1.0, "offroad": 0.5}

    # Timestep metrics
    assert len(rr.timestep_metrics) == 2

    collision_metric = rr.timestep_metrics[0]
    assert collision_metric.name == "collision_any"
    assert list(collision_metric.timestamps_us) == [1000, 2000, 3000]
    assert list(collision_metric.values) == [0.0, 1.0, 0.0]
    assert list(collision_metric.valid) == [True, True, True]
    assert collision_metric.time_aggregation == runtime_pb2.TIME_AGGREGATION_MAX

    offroad_metric = rr.timestep_metrics[1]
    assert offroad_metric.name == "offroad"
    assert list(offroad_metric.timestamps_us) == [1000, 2000]
    # bool values should be converted to floats
    assert list(offroad_metric.values) == [0.0, 1.0]
    assert list(offroad_metric.valid) == [True, True]
    assert offroad_metric.time_aggregation == runtime_pb2.TIME_AGGREGATION_MEAN


def test_build_simulation_return_supports_p90_metrics() -> None:
    request = runtime_pb2.SimulationRequest(
        rollout_specs=[
            _rollout_spec(Scene(ClipDataSource("clipgt-s1", "artifact-uuid"), T0_AUTO))
        ]
    )
    eval_result = ScenarioEvalResult(
        timestep_metrics=[
            MetricReturn(
                name="frame_quality_score",
                timestamps_us=[1000, 2000],
                values=[0.1, 0.9],
                valid=[True, True],
                time_aggregation=AggregationType.P90,
            )
        ],
        aggregated_metrics={"frame_quality_score": 0.82},
    )
    result = JobResult(
        request_id="r1",
        job_id="j1",
        rollout_spec_index=0,
        success=True,
        error=None,
        error_traceback=None,
        rollout_uuid="uuid-1",
        eval_result=eval_result,
    )

    ret = build_simulation_return(
        request=request, version_ids=_version_ids(), results=[result]
    )

    assert (
        ret.rollout_returns[0].timestep_metrics[0].time_aggregation
        == runtime_pb2.TIME_AGGREGATION_P90
    )


def test_build_simulation_return_appends_plan_series() -> None:
    """The plan scorer's series ride in the rollout return after the timestep metrics;
    the aggregated metrics stay as the evaluator computed them."""
    request = runtime_pb2.SimulationRequest(
        rollout_specs=[
            _rollout_spec(Scene(ClipDataSource("clipgt-s1", "artifact-uuid"), T0_AUTO))
        ]
    )
    eval_result = _make_eval_result()
    eval_result.plan_metrics = [
        MetricReturn(
            name="plan/collision/k=0/h=0",
            timestamps_us=[1000],
            values=[True],
            valid=[True],
            time_aggregation=AggregationType.MEAN,
        )
    ]
    result = JobResult(
        request_id="r1",
        job_id="j1",
        rollout_spec_index=0,
        success=True,
        error=None,
        error_traceback=None,
        rollout_uuid="uuid-1",
        eval_result=eval_result,
    )

    ret = build_simulation_return(
        request=request, version_ids=_version_ids(), results=[result]
    )

    rollout_return = ret.rollout_returns[0]
    names = [metric.name for metric in rollout_return.timestep_metrics]
    assert names[-1] == "plan/collision/k=0/h=0"
    assert list(rollout_return.timestep_metrics[-1].values) == [1.0]
    assert "plan/collision/k=0/h=0" not in rollout_return.aggregated_metrics


def test_build_simulation_return_mixed_results_with_and_without_eval() -> None:
    """One result has eval metrics, the other does not (e.g. failed rollout)."""
    request = runtime_pb2.SimulationRequest(
        rollout_specs=[
            _rollout_spec(
                Scene(ClipDataSource("clipgt-s1", "artifact-uuid"), T0_AUTO), 2
            )
        ]
    )
    results = [
        JobResult(
            request_id="r1",
            job_id="j1",
            rollout_spec_index=0,
            success=True,
            error=None,
            error_traceback=None,
            rollout_uuid="uuid-1",
            eval_result=_make_eval_result(),
        ),
        JobResult(
            request_id="r1",
            job_id="j2",
            rollout_spec_index=0,
            success=False,
            error="invalid scene",
            error_traceback=None,
            rollout_uuid="uuid-2",
            error_code=runtime_pb2.ROLLOUT_ERROR_CODE_INVALID_SCENE,
            eval_result=None,
        ),
    ]

    ret = build_simulation_return(
        request=request, version_ids=_version_ids(), results=results
    )

    assert len(ret.rollout_returns) == 2

    # First rollout: has metrics
    rr0 = ret.rollout_returns[0]
    assert rr0.success is True
    assert rr0.error_code == runtime_pb2.ROLLOUT_ERROR_CODE_NONE
    assert len(rr0.timestep_metrics) == 2
    assert dict(rr0.aggregated_metrics) == {"collision_any": 1.0, "offroad": 0.5}

    # Second rollout: no metrics
    rr1 = ret.rollout_returns[1]
    assert rr1.success is False
    assert rr1.error == "invalid scene"
    assert rr1.error_code == runtime_pb2.ROLLOUT_ERROR_CODE_INVALID_SCENE
    assert len(rr1.timestep_metrics) == 0
    assert dict(rr1.aggregated_metrics) == {}
