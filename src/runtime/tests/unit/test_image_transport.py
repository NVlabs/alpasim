# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Request admission and worker dispatch for CUDA IPC camera observations."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from alpasim_grpc.v0 import egodriver_pb2, runtime_pb2
from alpasim_runtime.daemon.engine import (
    InvalidRequestError,
    build_pending_jobs_from_request,
)
from alpasim_runtime.image_transport import RAW_IMAGE_TRANSPORT as PROFILE
from alpasim_runtime.services.driver_service import DriverService
from alpasim_utils.types import ClipDataSource, Scene, scene_to_proto


def request(*profiles):
    value = runtime_pb2.SimulationRequest(n_concurrent_per_driver=4)
    for profile in profiles:
        value.available_drivers.add(
            ip="127.0.0.1", port=8000, image_transport_profile=profile
        )
    spec = value.rollout_specs.add(
        nr_rollouts=2, random_seed=42, session_uuids=["one", "two"]
    )
    spec.scene.CopyFrom(scene_to_proto(Scene(ClipDataSource("clip", "usdz"), 0)))
    return value


def test_canonical_profile_defaults_and_admission_leave_seed_order_unchanged():
    default = request("")
    raw = request(PROFILE)

    def resolve(scene):
        return scene

    a = build_pending_jobs_from_request(default, "request", resolve)
    b = build_pending_jobs_from_request(raw, "request", resolve)
    assert (
        [(j.session_uuid, j.session_seed) for j in a]
        == [(j.session_uuid, j.session_seed) for j in b]
        == [("one", 42), ("two", 43)]
    )
    assert [j.image_transport_profile for j in a] == ["", ""]
    assert [j.image_transport_profile for j in b] == [PROFILE, PROFILE]
    assert not runtime_pb2.SimulationRequest.DriverAddress(
        ip="127.0.0.1", port=8000
    ).image_transport_profile
    for profiles in [("unknown",), ("", PROFILE)]:
        with pytest.raises(InvalidRequestError):
            build_pending_jobs_from_request(request(*profiles), "r", resolve)


@pytest.mark.parametrize(
    ("profiles", "expected"), [((), PROFILE), (("",), ""), ((PROFILE,), PROFILE)]
)
def test_configured_profile_applies_only_to_configured_drivers(profiles, expected):
    jobs = build_pending_jobs_from_request(
        request(*profiles),
        "request",
        lambda scene: scene,
        configured_driver_profile=PROFILE,
    )
    assert [job.image_transport_profile for job in jobs] == [expected, expected]


def test_assigned_profile_survives_worker_pickle_and_default_is_inline():
    import pickle

    from alpasim_runtime.address_pool import ServiceAddress
    from alpasim_runtime.worker.ipc import AssignedRolloutJob, ServiceEndpoints

    endpoints = ServiceEndpoints(
        *[ServiceAddress("same:1", skip=False) for _ in range(5)]
    )
    original = AssignedRolloutJob(
        "request",
        "job",
        Scene(ClipDataSource("clip", "usdz"), 0),
        0,
        endpoints,
        "fifo",
        0,
    )
    assert original.image_transport_profile == ""
    selected = replace(original, image_transport_profile=PROFILE)
    assert pickle.loads(pickle.dumps(selected)) == selected
    assert replace(selected, image_transport_profile="") != selected


def test_unset_driver_never_dispatches_raw_and_unknown_profile_rejects():
    with pytest.raises(ValueError, match="Unsupported image transport profile"):
        DriverService("unused", image_transport_profile="unknown")
    with pytest.raises(ValueError):
        DriverService("unused", skip=True, image_transport_profile=PROFILE)

    with pytest.raises(ValueError, match="outside the admitted driver session"):
        asyncio.run(
            DriverService("unused").prepare_camera_buffers(
                egodriver_pb2.CameraBufferRequest()
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("renderer", "active sensorsim and driver"),
        ("aggregated", "NONE or BATCH_RENDER_RGB"),
        ("cached_frames", "inline frame caching"),
        ("frame_quality", "frame-quality scoring"),
        ("missing_pair", "same-GPU renderer"),
        ("unknown_renderer", "same-GPU renderer"),
    ],
)
async def test_daemon_rejects_invalid_raw_before_dispatch(fault, message):
    from unittest.mock import AsyncMock

    from alpasim_runtime.address_pool import AddressPool
    from alpasim_runtime.config import RenderBundling, RendererKind
    from alpasim_runtime.daemon.engine import DaemonEngine

    engine = DaemonEngine(
        user_config="user.yaml",
        network_config="network.yaml",
        eval_config="eval.yaml",
        log_dir="logs",
    )
    engine._started = True
    engine._scene_registry = SimpleNamespace(resolve=lambda scene: scene)
    dispatch = AsyncMock()
    engine._scheduler = SimpleNamespace(submit_request=dispatch)
    engine._runtime_context = SimpleNamespace(
        config=SimpleNamespace(
            user=SimpleNamespace(
                renderer=SimpleNamespace(kind=RendererKind.sensorsim),
                simulation_config=SimpleNamespace(
                    render_bundling=(
                        RenderBundling.RENDER_AGGREGATED
                        if fault == "aggregated"
                        else RenderBundling.BATCH_RENDER_RGB
                    ),
                    force_gt_frame_cache=SimpleNamespace(
                        enabled=fault == "cached_frames"
                    ),
                    write_asl=True,
                ),
            )
        ),
        eval_config=SimpleNamespace(enabled=False),
        pools={
            "renderer": AddressPool(
                ["render-a:8000", "render-b:8000"], 1, skip=fault == "renderer"
            ),
            "frame_quality": AddressPool(
                ["frame-quality:8000"], 1, skip=fault != "frame_quality"
            ),
        },
    )
    raw_request = request(PROFILE)
    if fault != "missing_pair":
        raw_request.available_drivers[0].raw_renderer_address = (
            "missing:8000" if fault == "unknown_renderer" else "render-a:8000"
        )
    with pytest.raises(InvalidRequestError, match=message):
        await engine.simulate(raw_request)
    dispatch.assert_not_called()


def test_actual_scheduler_dispatch_retains_profile_with_original_reservations():
    from alpasim_runtime.address_pool import AddressPool
    from alpasim_runtime.daemon.scheduler import DaemonScheduler

    async def exercise():
        class CpuWorker:
            """Only worker execution is a sink; original scheduler/pools execute."""

            def __init__(self):
                self.jobs = []
                self.results = asyncio.Queue()

            def submit_assigned_job(self, job):
                self.jobs.append(job)

            async def poll_result(self):
                return await self.results.get()

            def check_for_crashes(self):
                pass

        worker = CpuWorker()
        pools = {
            name: AddressPool([name + ":1"], n_concurrent=4, skip=False)
            for name in ("driver", "renderer", "physics", "trafficsim", "controller")
        }
        scheduler = DaemonScheduler(
            pools=pools,
            runtime=worker,
            max_rollout_retries=0,
            clip_affine_dispatch=SimpleNamespace(
                enabled=False, cache_refresh_interval_s=None
            ),
        )
        jobs = build_pending_jobs_from_request(
            request(PROFILE), "actual-request", lambda x: x
        )
        try:
            await scheduler.submit_request("actual-request", jobs)
            assert len(worker.jobs) == 2
            assert [
                (j.session_uuid, j.session_seed, j.image_transport_profile)
                for j in worker.jobs
            ] == [("one", 42, PROFILE), ("two", 43, PROFILE)]
            assert all(j.endpoints.driver.address == "driver:1" for j in worker.jobs)
            assert len(scheduler._in_flight) == 2
        finally:
            await scheduler.shutdown(reason="bounded CPU source test")

    asyncio.run(exercise())
