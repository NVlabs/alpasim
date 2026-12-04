# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import asyncio
import multiprocessing as mp
import sys
import threading
from multiprocessing import Queue
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import alpasim_runtime.worker.runtime as worker_runtime_module
import pytest
from alpasim_runtime.address_pool import AddressPool, ServiceAddress
from alpasim_runtime.config import (
    EndpointAddresses,
    NetworkSimulatorConfig,
    RendererConfig,
    RendererKind,
    ServiceEndpoint,
    UserSimulatorConfig,
    VideoModelConfig,
)
from alpasim_runtime.runtime_context import (
    ALL_SKIP_PER_WORKER_CONCURRENCY,
    compute_max_in_flight,
    compute_num_consumers_per_worker,
    create_address_pools,
    parse_simulator_config,
)
from alpasim_runtime.worker.ipc import (
    AssignedRolloutJob,
    JobResult,
    ServiceEndpoints,
    _ShutdownSentinel,
)
from alpasim_runtime.worker.runtime import WorkerRuntime
from alpasim_utils.types import T0_AUTO, ClipDataSource, Scene


def _report_worker_start_method(args: SimpleNamespace) -> None:
    args.result_queue.put(mp.get_start_method())
    args.ready_event.set()


def _wait_then_signal_ready(args: SimpleNamespace) -> None:
    assert args.release.wait(timeout=30)
    args.ready_event.set()
    assert isinstance(args.job_queue.get(timeout=30), _ShutdownSentinel)


def _exit_before_ready(_args: SimpleNamespace) -> None:
    sys.exit(1)


def _exit_after_ready(args: SimpleNamespace) -> None:
    args.ready_event.set()
    sys.exit(1)


def _make_pools(
    driver_cap: int = 2,
    renderer_cap: int = 2,
    physics_cap: int = 2,
    trafficsim_cap: int = 2,
    controller_cap: int = 2,
    driver_skip: bool = False,
    renderer_skip: bool = False,
    physics_skip: bool = False,
    trafficsim_skip: bool = False,
    controller_skip: bool = False,
) -> dict[str, AddressPool]:
    return {
        "driver": AddressPool(["driver:50051"], driver_cap, skip=driver_skip),
        "renderer": AddressPool(["sensorsim:50052"], renderer_cap, skip=renderer_skip),
        "physics": AddressPool(["physics:50053"], physics_cap, skip=physics_skip),
        "trafficsim": AddressPool(
            ["trafficsim:50054"], trafficsim_cap, skip=trafficsim_skip
        ),
        "controller": AddressPool(
            ["controller:50055"], controller_cap, skip=controller_skip
        ),
    }


def _make_config_mock(nr_workers: int = 1) -> MagicMock:
    config = MagicMock()
    config.user.nr_workers = nr_workers
    config.user.eval_processes = None
    config.user.smooth_trajectories = True
    config.user.clip_affine_dispatch.enabled = False
    config.user.clip_affine_dispatch.max_renderers_per_clip = 2
    config.user.clip_affine_dispatch.max_clips_per_renderer = None
    config.user.simulation_config.force_gt_frame_cache.enabled = False
    config.user.simulation_config.ego_mask_overrides_file = None
    config.user.simulation_config.nav_instruction.source = "geometry"
    config.user.renderer = RendererConfig(kind=RendererKind.sensorsim)
    config.user.endpoints.driver.skip = False
    config.user.endpoints.driver.n_concurrent_rollouts = 2
    config.user.endpoints.renderer.skip = False
    config.user.endpoints.renderer.n_concurrent_rollouts = 2
    config.user.endpoints.physics.skip = False
    config.user.endpoints.physics.n_concurrent_rollouts = 2
    config.user.endpoints.trafficsim.skip = False
    config.user.endpoints.trafficsim.n_concurrent_rollouts = 2
    config.user.endpoints.controller.skip = False
    config.user.endpoints.controller.n_concurrent_rollouts = 2
    config.user.endpoints.frame_quality.skip = True
    config.user.endpoints.frame_quality.n_concurrent_rollouts = 0

    config.network.driver.endpoints = [ServiceEndpoint("driver:50051")]
    config.network.renderer.endpoints = [ServiceEndpoint("sensorsim:50052")]
    config.network.physics.endpoints = [ServiceEndpoint("physics:50053")]
    config.network.trafficsim.endpoints = [ServiceEndpoint("trafficsim:50054")]
    config.network.controller.endpoints = [ServiceEndpoint("controller:50055")]
    config.network.frame_quality.endpoints = []

    return config


class TestComputeMaxInFlight:
    def test_bottleneck_is_min_capacity(self) -> None:
        pools = _make_pools(
            driver_cap=4,
            renderer_cap=2,
            physics_cap=6,
            trafficsim_cap=3,
            controller_cap=5,
        )
        assert compute_max_in_flight(pools, _make_config_mock()) == 2

    def test_mixed_skip_and_non_skip(self) -> None:
        pools = _make_pools(
            driver_cap=4,
            renderer_cap=0,
            physics_cap=6,
            trafficsim_cap=0,
            controller_cap=0,
            renderer_skip=True,
            trafficsim_skip=True,
            controller_skip=True,
        )
        assert compute_max_in_flight(pools, _make_config_mock()) == 4

    def test_all_skip_uses_fixed_per_worker_cap(self) -> None:
        pools = _make_pools(
            driver_cap=0,
            renderer_cap=0,
            physics_cap=0,
            trafficsim_cap=0,
            controller_cap=0,
            driver_skip=True,
            renderer_skip=True,
            physics_skip=True,
            trafficsim_skip=True,
            controller_skip=True,
        )
        assert compute_max_in_flight(pools, _make_config_mock(nr_workers=3)) == (
            3 * ALL_SKIP_PER_WORKER_CONCURRENCY
        )

    def test_zero_capacity_raises(self) -> None:
        pools = _make_pools(driver_cap=0, physics_cap=2)
        with pytest.raises(ValueError, match="Service 'driver' has zero capacity"):
            compute_max_in_flight(pools, _make_config_mock())

    def test_enabled_frame_quality_does_not_limit_rollout_concurrency(self) -> None:
        pools = _make_pools(
            driver_cap=4,
            renderer_cap=4,
            physics_cap=4,
            trafficsim_cap=4,
            controller_cap=4,
        )
        pools["frame_quality"] = AddressPool(
            ["quality:50056"], n_concurrent=1, skip=False
        )
        config = _make_config_mock()
        config.user.endpoints.frame_quality.skip = False
        config.user.endpoints.frame_quality.n_concurrent_rollouts = 1
        config.network.frame_quality.endpoints = [ServiceEndpoint("quality:50056")]

        assert compute_max_in_flight(pools, config) == 4


class TestComputeNumConsumersPerWorker:
    def test_uses_job_count_cap_for_batch(self) -> None:
        consumers = compute_num_consumers_per_worker(
            max_in_flight=8,
            nr_workers=4,
            job_count=2,
        )
        assert consumers == 1

    def test_uses_full_max_when_job_count_not_set(self) -> None:
        consumers = compute_num_consumers_per_worker(
            max_in_flight=8,
            nr_workers=4,
            job_count=None,
        )
        assert consumers == 2

    def test_invalid_worker_count_raises(self) -> None:
        with pytest.raises(ValueError, match="nr_workers"):
            compute_num_consumers_per_worker(
                max_in_flight=1,
                nr_workers=0,
                job_count=1,
            )


def test_create_address_pools_builds_expected_service_pools() -> None:
    config = _make_config_mock(nr_workers=2)
    config.user.endpoints.driver.skip = True
    config.user.endpoints.driver.n_concurrent_rollouts = 7

    pools = create_address_pools(config)

    assert set(pools.keys()) == {
        "driver",
        "renderer",
        "physics",
        "trafficsim",
        "controller",
        "frame_quality",
    }
    assert pools["driver"].skip is True
    assert pools["driver"].total_capacity is None
    assert pools["frame_quality"].skip is True
    assert pools["physics"].skip is False
    assert pools["physics"].total_capacity == 2


def test_create_address_pools_adds_renderer_service() -> None:
    config = _make_config_mock(nr_workers=2)
    config.user.renderer = RendererConfig(
        kind=RendererKind.video_model,
        video_model_config=VideoModelConfig(),
    )
    # Use the real EndpointAddresses dataclass (not a MagicMock with attribute
    # auto-vivification) so the test catches schema mismatches in
    # create_address_pools' renderer-service code path.
    config.network.renderer = EndpointAddresses(
        endpoints=[ServiceEndpoint("renderer:50056")]
    )

    pools = create_address_pools(config)

    assert "renderer" in pools
    assert pools["renderer"].skip is False
    assert pools["renderer"].total_capacity == 2


def test_create_address_pools_allows_skipped_renderer_without_addresses() -> None:
    config = _make_config_mock(nr_workers=2)
    config.user.endpoints.renderer.skip = True
    config.network.renderer = EndpointAddresses(endpoints=[])

    pools = create_address_pools(config)

    assert "renderer" in pools
    assert pools["renderer"].skip is True
    assert pools["renderer"].total_capacity is None


def test_create_address_pools_requires_endpoint_for_active_renderer() -> None:
    config = _make_config_mock(nr_workers=2)
    config.user.renderer = RendererConfig(
        kind=RendererKind.video_model,
        video_model_config=VideoModelConfig(),
    )
    config.user.endpoints.renderer.skip = False
    config.network.renderer = EndpointAddresses(endpoints=[])

    with pytest.raises(ValueError, match="Service 'renderer'"):
        create_address_pools(config)


def test_parse_simulator_config_rejects_sensorsim_with_video_model_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config_mock()
    config.user.renderer = RendererConfig(
        kind=RendererKind.sensorsim,
        video_model_config=VideoModelConfig(),
    )

    _stub_parse_inputs(monkeypatch, config)

    with pytest.raises(
        ValueError,
        match=r"runtime\.renderer\.video_model_config is only valid",
    ):
        parse_simulator_config("user.yaml", "network.yaml")


def test_parse_simulator_config_rejects_video_model_without_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config_mock()
    config.user.renderer = RendererConfig(
        kind=RendererKind.video_model,
        video_model_config=None,
    )

    _stub_parse_inputs(monkeypatch, config)

    with pytest.raises(
        ValueError,
        match=r"runtime\.renderer\.video_model_config is required",
    ):
        parse_simulator_config("user.yaml", "network.yaml")


def test_parse_simulator_config_rejects_zero_eval_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config_mock()
    config.user.eval_processes = 0

    _stub_parse_inputs(monkeypatch, config)

    with pytest.raises(ValueError, match=r"runtime\.eval_processes"):
        parse_simulator_config("user.yaml", "network.yaml")


def test_parse_simulator_config_rejects_missing_renderer_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config_mock()
    config.user.renderer = RendererConfig()

    _stub_parse_inputs(monkeypatch, config)

    with pytest.raises(ValueError, match=r"runtime\.renderer\.kind is required"):
        parse_simulator_config("user.yaml", "network.yaml")


def test_parse_simulator_config_accepts_only_selected_renderer_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config_mock()
    config.user.renderer = RendererConfig(
        kind=RendererKind.video_model,
        video_model_config=VideoModelConfig(),
    )

    _stub_parse_inputs(monkeypatch, config)

    parsed = parse_simulator_config("user.yaml", "network.yaml")

    assert parsed.user is config.user
    assert parsed.network is config.network


def _stub_parse_inputs(monkeypatch: pytest.MonkeyPatch, config: MagicMock) -> None:
    def fake_typed_parse_config(path: str, config_type):
        del path
        if config_type is UserSimulatorConfig:
            return config.user
        if config_type is NetworkSimulatorConfig:
            return config.network
        raise AssertionError(f"Unexpected config type {config_type}")

    monkeypatch.setattr(
        "alpasim_runtime.runtime_context.typed_parse_config",
        fake_typed_parse_config,
    )


def _make_endpoints() -> ServiceEndpoints:
    return ServiceEndpoints(
        driver=ServiceAddress("driver:50051", skip=False),
        renderer=ServiceAddress("sensorsim:50052", skip=False),
        physics=ServiceAddress("physics:50053", skip=False),
        trafficsim=ServiceAddress("trafficsim:50054", skip=False),
        controller=ServiceAddress("controller:50055", skip=False),
    )


def _make_assigned_job(request_id: str, job_id: str) -> AssignedRolloutJob:
    return AssignedRolloutJob(
        request_id=request_id,
        job_id=job_id,
        scene=Scene(
            ClipDataSource("clip-A", "uuid-for-clip-A"),
            T0_AUTO,
        ),
        rollout_spec_index=0,
        endpoints=_make_endpoints(),
        dispatch_kind="fifo",
        scheduler_wait_seconds=0.0,
    )


@pytest.mark.asyncio
async def test_worker_runtime_lifecycle_inline() -> None:
    job_queue: Queue = Queue()
    result_queue: Queue = Queue()

    async def _fake_worker() -> None:
        loop = asyncio.get_running_loop()
        while True:
            queued = await loop.run_in_executor(None, job_queue.get)
            if isinstance(queued, _ShutdownSentinel):
                break
            assert isinstance(queued, AssignedRolloutJob)
            result_queue.put(
                JobResult(
                    request_id=queued.request_id,
                    job_id=queued.job_id,
                    rollout_spec_index=queued.rollout_spec_index,
                    success=True,
                    error=None,
                    error_traceback=None,
                    rollout_uuid=f"uuid-{queued.job_id}",
                )
            )

    runtime = WorkerRuntime(
        job_queue=job_queue,
        result_queue=result_queue,
        worker_args=[],
        inline_main=_fake_worker,
    )
    runtime.submit_assigned_job(_make_assigned_job("req-1", "job-1"))

    result = await runtime.poll_result()
    assert result is not None
    assert result.request_id == "req-1"
    assert result.job_id == "job-1"

    await runtime.stop()


@pytest.mark.asyncio
async def test_inline_worker_shutdown_reports_failure() -> None:
    async def crash() -> None:
        raise RuntimeError("Worker crashed before shutdown")

    eval_pool = MagicMock()
    runtime = WorkerRuntime(
        job_queue=Queue(),
        result_queue=Queue(),
        worker_args=[],
        inline_main=crash,
        eval_pool=eval_pool,
    )
    await asyncio.sleep(0)

    with pytest.raises(RuntimeError, match="Worker crashed before shutdown"):
        await runtime.stop()
    eval_pool.shutdown.assert_called_once_with()


@pytest.mark.asyncio
async def test_worker_runtime_starts_subprocesses_with_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process_context = mp.get_context("spawn")
    job_queue = process_context.Queue()
    result_queue = process_context.Queue()
    monkeypatch.setattr(
        worker_runtime_module,
        "worker_main",
        _report_worker_start_method,
    )

    runtime = WorkerRuntime(
        job_queue=job_queue,
        result_queue=result_queue,
        worker_args=[
            SimpleNamespace(
                result_queue=result_queue,
                ready_event=process_context.Event(),
            )
        ],
    )

    try:
        await runtime.wait_until_ready(timeout=30)
        assert result_queue.get(timeout=10) == "spawn"
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("inline", [True, False], ids=["inline", "spawn"])
async def test_worker_runtime_observes_readiness_at_deadline(
    monkeypatch: pytest.MonkeyPatch, inline: bool
) -> None:
    context = mp.get_context("spawn")
    args = SimpleNamespace(
        job_queue=context.Queue(),
        release=context.Event(),
        ready_event=context.Event(),
    )

    async def inline_worker() -> None:
        await asyncio.to_thread(_wait_then_signal_ready, args)

    monkeypatch.setattr(worker_runtime_module, "worker_main", _wait_then_signal_ready)
    runtime = WorkerRuntime(
        job_queue=args.job_queue,
        result_queue=context.Queue(),
        worker_args=[args],
        inline_main=inline_worker if inline else None,
    )
    deadline = asyncio.timeout(None)

    async def expire_during_poll(delay: float) -> None:
        args.release.set()
        assert await asyncio.to_thread(args.ready_event.wait, 25)
        deadline.reschedule(asyncio.get_running_loop().time())
        await asyncio.sleep(delay)

    try:
        with monkeypatch.context() as poll:
            poll.setattr(
                worker_runtime_module,
                "asyncio",
                SimpleNamespace(timeout=lambda _: deadline, sleep=expire_during_poll),
            )
            await runtime.wait_until_ready(timeout=30)
        assert deadline.expired()
    finally:
        args.release.set()
        await runtime.stop()


@pytest.mark.asyncio
async def test_worker_runtime_rejects_spawned_worker_exit_before_ready(
    monkeypatch,
) -> None:
    process_context = mp.get_context("spawn")
    monkeypatch.setattr(worker_runtime_module, "worker_main", _exit_before_ready)
    runtime = WorkerRuntime(
        job_queue=process_context.Queue(),
        result_queue=process_context.Queue(),
        worker_args=[SimpleNamespace(ready_event=process_context.Event())],
    )

    try:
        with pytest.raises(RuntimeError, match=r"1 worker\(s\) crashed\."):
            await runtime.wait_until_ready(timeout=10)
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_worker_runtime_rejects_spawned_worker_exit_after_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process_context = mp.get_context("spawn")
    ready_event = process_context.Event()
    monkeypatch.setattr(worker_runtime_module, "worker_main", _exit_after_ready)
    runtime = WorkerRuntime(
        job_queue=process_context.Queue(),
        result_queue=process_context.Queue(),
        worker_args=[SimpleNamespace(ready_event=ready_event)],
    )

    try:
        process = runtime._workers[0]
        process.join(timeout=30)
        assert ready_event.is_set()
        assert process.exitcode == 1
        with pytest.raises(RuntimeError, match=r"1 worker\(s\) crashed\."):
            await runtime.wait_until_ready(timeout=1)
    finally:
        await runtime.stop()


def test_worker_runtime_starts_workers_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start that blocks until its child reads its arguments must not serialize.

    Each fake start waits at one barrier for all the others, so serial starts
    would break it. On IAD, 256 serial starts took 12 min.
    """
    barrier = threading.Barrier(4, timeout=10)

    class _BarrierProcess:
        def __init__(self, target: object, args: tuple[object, ...]) -> None:
            del target, args

        def start(self) -> None:
            barrier.wait()

    monkeypatch.setattr(
        worker_runtime_module,
        "_SPAWN_CONTEXT",
        SimpleNamespace(Process=_BarrierProcess),
    )

    WorkerRuntime(
        job_queue=Queue(),
        result_queue=Queue(),
        worker_args=cast(list, [SimpleNamespace(ready_event=None)] * 4),
    )

    assert not barrier.broken


def test_worker_runtime_check_for_crashes_raises() -> None:
    class _DeadProcess:
        exitcode = 1

        @staticmethod
        def is_alive() -> bool:
            return False

    runtime = WorkerRuntime(
        job_queue=Queue(),
        result_queue=Queue(),
        worker_args=[],
    )
    runtime._workers = cast(list, [_DeadProcess()])

    with pytest.raises(RuntimeError, match="crashed"):
        runtime.check_for_crashes()
