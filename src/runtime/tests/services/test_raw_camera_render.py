# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Exercise the two service boundaries with the generated gRPC wire contracts."""

from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import egodriver_pb2 as ego
from alpasim_grpc.v0 import egodriver_pb2_grpc as driver_rpc
from alpasim_grpc.v0 import sensorsim_pb2 as nre
from alpasim_grpc.v0 import sensorsim_pb2_grpc as nre_rpc
from alpasim_runtime.image_transport import RAW_IMAGE_TRANSPORT
from alpasim_runtime.services.driver_service import DriverService
from alpasim_runtime.services.sensorsim_service import SensorsimService
from alpasim_runtime.services.service_base import SessionInfo
from alpasim_runtime.services.session_configs import DriverSessionConfig
from alpasim_utils.geometry import Pose
from alpasim_utils.scenario import AABB
from alpasim_utils.scene_artifact_headers import artifact_path_from_metadata

import grpc

CLIP_ARTIFACT = "/scenes/clip.usdz"
GPU_UUID = bytes(range(16))


class Driver(driver_rpc.EgodriverServiceServicer):
    def __init__(self):
        self.images = []
        self.grants = []
        self.pool_id = "pool"
        self.release = None
        self.capacity = 2
        self.close = None
        self.lose_observation_reply = False
        self.placement = None

    async def start_session(self, request, context):
        return common.SessionRequestStatus()

    async def prepare_camera_buffers(self, request, context):
        self.grants.append(request)
        if self.placement is None:
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            device = ego.CameraBufferGrant.Placement.Device(
                linux_boot_id=boot_id, cuda_device_uuid=GPU_UUID
            )
            self.placement = ego.CameraBufferGrant.Placement(
                renderer_address=request.renderer_address,
                renderer=device,
                driver=device,
            )
        return ego.CameraBufferGrant(
            ipc_session_id=self.pool_id,
            buffer_count=self.capacity,
            releases=[self.release] if self.release else [],
            placement=self.placement,
        )

    async def submit_image_observation(self, request, context):
        self.images.append(request)
        if self.lose_observation_reply:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "lost observation reply")
        return common.Empty()

    async def close_session(self, request, context):
        self.close = request
        return common.Empty()


class Renderer(nre_rpc.SensorsimServiceServicer):
    def __init__(self):
        self.requests = []
        self.inline_requests = []
        self.scalar_fault = None
        self.live = set()
        self.live_by_pool = {}
        self.lose_reply = False
        self.batch_fault = None
        self.batches = []
        self.server_wait = False

    async def maybe_reject_backend_wait(self, context):
        if self.server_wait:
            self.server_wait = False
            await context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED,
                "Backend wait aborted: cache_key=clip reason=SERVER_TIMEOUT",
            )

    async def batch_render_camera(self, request, context):
        for item in request.items:
            assert (
                artifact_path_from_metadata(
                    context.invocation_metadata(), item.request.scene_id
                )
                == CLIP_ARTIFACT
            )
        self.batches.append(request)
        await self.maybe_reject_backend_wait(context)
        reply = nre.BatchCameraRenderReturn()
        for i, item in reversed(list(enumerate(request.items))):
            camera_name = item.camera_name
            if i == 2 and self.batch_fault == "foreign_camera":
                camera_name = "outside-the-exposure"
            elif i == 2 and self.batch_fault == "duplicate_camera":
                camera_name = request.items[0].camera_name
            reply.items.add(
                camera_name=camera_name,
                success=not (self.batch_fault == "partial" and i == 2),
                result=nre.CameraRenderReturn(
                    camera_render_outputs=[
                        nre.CameraRenderOutput(
                            format="rgb_uint8_planar",
                            image_width=item.request.resolution_w,
                            image_height=item.request.resolution_h,
                            buffer_id=0 if self.batch_fault == "duplicate" else i,
                        )
                    ]
                ),
            )
        if self.batch_fault == "lost":
            await context.abort(grpc.StatusCode.UNAVAILABLE, "lost batch reply")
        return reply

    async def render_rgb(self, request, context):
        assert (
            artifact_path_from_metadata(context.invocation_metadata(), request.scene_id)
            == CLIP_ARTIFACT
        )
        self.inline_requests.append(request)
        return nre.RGBRenderReturn(image_bytes=b"jpeg")

    async def render_camera(self, request, context):
        assert (
            artifact_path_from_metadata(context.invocation_metadata(), request.scene_id)
            == CLIP_ARTIFACT
        )
        self.requests.append(request)
        await self.maybe_reject_backend_wait(context)
        assert request.use_cuda_ipc
        assert list(request.render_products) == [nre.CAMERA_RENDER_PRODUCT_COLOR]
        self.live = self.live_by_pool.setdefault(request.ipc_session_id, set())
        if request.HasField("released_buffer_id"):
            self.live.remove(request.released_buffer_id)
        slot = min({0, 1} - self.live)
        self.live.add(slot)
        if self.lose_reply:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "lost render reply")
        output = nre.CameraRenderOutput(
            format="rgb_uint8_planar",
            buffer_id=slot,
            image_width=request.resolution_w,
            image_height=request.resolution_h,
        )
        if self.scalar_fault == "wrong-width":
            output.image_width += 1
        if self.scalar_fault == "wrong-product":
            output.render_product = nre.CAMERA_RENDER_PRODUCT_DISTANCE_COLORIZED
        if self.scalar_fault == "inline-bytes":
            output.image_bytes = b"unexpected"
        response = nre.CameraRenderReturn()
        if self.scalar_fault != "missing-output":
            response.camera_render_outputs.append(output)
        if self.scalar_fault == "extra-output":
            response.camera_render_outputs.append(output)
        return response


@pytest_asyncio.fixture
async def camera_services():
    async with AsyncExitStack() as stack:

        async def bind(servicer, register):
            server = grpc.aio.server()
            register(servicer, server)
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            stack.push_async_callback(server.stop, 0)
            return f"127.0.0.1:{port}"

        driver, renderer = Driver(), Renderer()
        da = await bind(driver, driver_rpc.add_EgodriverServiceServicer_to_server)
        ra = await bind(renderer, nre_rpc.add_SensorsimServiceServicer_to_server)

        async def connect(raw=True):
            drv = DriverService(
                da, image_transport_profile=RAW_IMAGE_TRANSPORT if raw else ""
            )
            sensor = SensorsimService(
                ra,
                False,
                MagicMock(),
                artifact_paths={"clip": CLIP_ARTIFACT},
                image_transport=drv if raw else None,
            )
            session = SessionInfo(
                "rollout", AsyncMock(), SimpleNamespace(ego_mask_camera_logical_ids=[])
            )
            for client in (drv, sensor):
                await client._open_connection()
                stack.push_async_callback(client._close_connection)
                client.session_info = session
            sensor.get_available_ego_masks = AsyncMock(
                return_value=nre.AvailableEgoMasksReturn()
            )

            def build(
                ego_traj, traffic, camera, trigger, clip, fmt, mask, *, raw=False
            ):
                request_type = nre.CameraRenderRequest if raw else nre.RGBRenderRequest
                return request_type(
                    scene_id=clip,
                    resolution_w=4,
                    resolution_h=2,
                    camera_intrinsics=nre.CameraSpec(logical_id=camera.logical_id),
                    frame_start_us=trigger.time_range_us.start,
                    frame_end_us=trigger.time_range_us.stop,
                    image_format=fmt,
                )

            sensor.construct_rgb_render_request = build

            async def expose(t):
                image = await sensor.render(
                    ego_trajectory=None,
                    traffic_trajectories={},
                    trigger=SimpleNamespace(time_range_us=range(t, t + 1)),
                    camera=SimpleNamespace(logical_id="front"),
                    clip_id="clip",
                    image_format=nre.JPEG,
                )
                await drv.submit_image(image)

            expose.sensor = sensor
            return expose, drv

        yield connect, driver, renderer


@pytest.mark.parametrize(
    "mismatch", ["missing", "renderer", "host", "gpu", "foreign_loopback"]
)
@pytest.mark.asyncio
async def test_invalid_placement_never_dispatches_raw_render(camera_services, mismatch):
    connect, driver, renderer = camera_services
    expose, _ = await connect()
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    other_boot = "8f871a17-0b20-40e7-9684-7c2701a93170"
    device = ego.CameraBufferGrant.Placement.Device(
        linux_boot_id=boot_id, cuda_device_uuid=GPU_UUID
    )
    driver.placement = ego.CameraBufferGrant.Placement(
        renderer_address=expose.sensor.address, renderer=device, driver=device
    )
    if mismatch == "missing":
        driver.placement.Clear()
    elif mismatch == "renderer":
        driver.placement.renderer_address = "127.0.0.1:1"
    elif mismatch == "host":
        driver.placement.driver.linux_boot_id = other_boot
    elif mismatch == "gpu":
        driver.placement.driver.cuda_device_uuid = b"\x01" * 16
    else:
        driver.placement.driver.linux_boot_id = other_boot
        driver.placement.renderer.linux_boot_id = other_boot

    with pytest.raises(ValueError, match="RAW CUDA IPC"):
        await expose(10)

    assert len(driver.grants) == 1
    assert not renderer.requests
    assert not driver.images


@pytest.mark.asyncio
async def test_held_slot_survives_later_exposure_until_driver_releases(camera_services):
    connect, driver, nre_server = camera_services
    expose, client = await connect()
    await expose(10)
    assert driver.grants[0].renderer_address == expose.sensor.address
    await expose(20)  # First observation was ACKed but its GPU read is outstanding.
    assert nre_server.live == {0, 1}
    first = driver.images[0].camera_image.image_reference
    assert first == common.CameraBufferLease(
        ipc_session_id="pool", buffer_id=0, render_id=1
    )
    driver.release = first
    await expose(30)
    assert [r.HasField("released_buffer_id") for r in nre_server.requests] == [
        False,
        False,
        True,
    ]
    assert nre_server.requests[-1].released_buffer_id == 0
    for i, (grant, render, obs) in enumerate(
        zip(driver.grants, nre_server.requests, driver.images), 1
    ):
        assert grant.session_uuid == obs.session_uuid == "rollout"
        assert (
            grant.views[0].camera_id
            == render.camera_intrinsics.logical_id
            == obs.camera_image.logical_id
            == "front"
        )
        assert render.scene_id == "clip" and render.image_format == nre.RGB_UINT8_PLANAR
        assert render.frame_start_us == obs.camera_image.frame_start_us == i * 10
        assert render.frame_end_us == obs.camera_image.frame_end_us == i * 10 + 1
        assert (
            obs.camera_image.image_reference.render_id == grant.views[0].render_id == i
        )
        assert not obs.camera_image.image_bytes
    assert driver.images[-1].camera_image.image_reference.buffer_id == first.buffer_id
    await client._cleanup_session(client.session_info)
    assert not driver.close.quarantine_camera_pool


@pytest.mark.asyncio
async def test_stale_release_rejected_before_native_rpc(camera_services):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    await expose(10)
    driver.release = driver.images[0].camera_image.image_reference
    await expose(20)
    with pytest.raises(ValueError, match="stale"):
        await expose(30)
    assert len(renderer.requests) == 2
    await client._cleanup_session(client.session_info)
    assert driver.close.quarantine_camera_pool


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.asyncio
async def test_retries_confirmed_backend_wait_without_releasing_buffers(
    camera_services, batched
):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    renderer.server_wait = True
    if batched:
        driver.capacity = 6
        trigger = SimpleNamespace(time_range_us=range(10, 11))
        views = [(SimpleNamespace(logical_id=f"cam-{i}"), trigger) for i in range(6)]
        images, payload = await expose.sensor.batch_render(
            views, None, {}, "clip", nre.JPEG
        )
        assert payload is None
        for image in images:
            await client.submit_image(image)
        attempts = renderer.batches
    else:
        await expose(10)
        attempts = renderer.requests
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert len(driver.grants) == 1
    assert len(driver.images) == (6 if batched else 1)
    await client._cleanup_session(client.session_info)
    assert not driver.close.quarantine_camera_pool


@pytest.mark.asyncio
async def test_never_replays_a_release_on_confirmed_backend_wait(camera_services):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    await expose(10)
    driver.release = driver.images[0].camera_image.image_reference
    renderer.server_wait = True
    with pytest.raises(grpc.aio.AioRpcError, match="SERVER_TIMEOUT"):
        await expose(20)
    with pytest.raises(RuntimeError, match="unknown outcome"):
        await expose(30)
    assert len(renderer.requests) == 2
    assert renderer.requests[-1].HasField("released_buffer_id")
    assert len(driver.images) == 1
    await client._cleanup_session(client.session_info)
    assert driver.close.quarantine_camera_pool


@pytest.mark.asyncio
async def test_lost_render_reply_is_quarantined_without_retry(camera_services):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    renderer.lose_reply = True
    with pytest.raises(grpc.aio.AioRpcError):
        await expose(10)
    with pytest.raises(RuntimeError, match="unknown outcome"):
        await expose(20)
    assert len(renderer.requests) == len(driver.grants) == 1
    assert not driver.images
    await client._cleanup_session(client.session_info)
    assert driver.close.quarantine_camera_pool


@pytest.mark.asyncio
async def test_inline_path_calls_renderer_and_delivers_original_bytes(camera_services):
    connect, driver, renderer = camera_services
    expose, _ = await connect(raw=False)
    await expose(10)
    assert not driver.grants
    assert not renderer.requests
    assert len(renderer.inline_requests) == 1
    assert renderer.inline_requests[0].image_format == nre.JPEG
    assert driver.images[0].camera_image.image_bytes == b"jpeg"
    assert not driver.images[0].camera_image.HasField("image_reference")


@pytest.mark.parametrize(
    "fault",
    ["missing-output", "extra-output", "wrong-product", "inline-bytes", "wrong-width"],
)
@pytest.mark.asyncio
async def test_invalid_camera_output_quarantines_pool(camera_services, fault):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    renderer.scalar_fault = fault

    with pytest.raises(ValueError, match="RAW render|invalid or still-held"):
        await expose(10)
    with pytest.raises(RuntimeError, match="unknown outcome"):
        await expose(20)
    assert len(renderer.requests) == 1
    assert not driver.images
    await client._cleanup_session(client.session_info)
    assert driver.close.quarantine_camera_pool


@pytest.mark.asyncio
async def test_lost_observation_reply_quarantines_pool(camera_services):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    driver.lose_observation_reply = True
    with pytest.raises(grpc.aio.AioRpcError):
        await expose(10)
    with pytest.raises(RuntimeError, match="unknown outcome"):
        await expose(20)
    assert len(renderer.requests) == len(driver.images) == 1
    await client._cleanup_session(client.session_info)
    assert driver.close.quarantine_camera_pool


@pytest.mark.asyncio
async def test_full_pool_needs_an_explicit_release(camera_services):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    await expose(10)
    await expose(20)
    with pytest.raises(ValueError, match="full"):
        await expose(30)
    assert len(renderer.requests) == 2
    await client._cleanup_session(client.session_info)
    assert driver.close.quarantine_camera_pool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [None, "partial", "duplicate", "duplicate_camera", "foreign_camera", "lost"],
)
async def test_six_views_share_one_grant_and_native_batch(camera_services, fault):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    driver.capacity = 6
    renderer.batch_fault = fault
    cameras = [SimpleNamespace(logical_id=f"cam-{i}") for i in range(6)]
    trigger = SimpleNamespace(time_range_us=range(20, 21))

    async def render():
        return await expose.sensor.batch_render(
            [(c, trigger) for c in cameras], None, {}, "clip", nre.JPEG
        )

    if fault:
        with pytest.raises((ValueError, grpc.aio.AioRpcError)):
            await render()
        with pytest.raises(RuntimeError, match="unknown outcome"):
            await render()
    else:
        images, payload = await render()
        assert payload is None
        assert [im.camera_logical_id for im in images] == [
            c.logical_id for c in cameras
        ]
        assert [im.image_reference.buffer_id for im in images] == list(range(6))
        assert [im.image_reference.render_id for im in images] == list(range(1, 7))
        for image in images:
            await client.submit_image(image)
        assert len(driver.images) == 6

    assert len(driver.grants) == len(renderer.batches) == 1
    assert len(driver.grants[0].views) == len(renderer.batches[0].items) == 6
    assert all(
        v.request.use_cuda_ipc and v.request.ipc_session_id == "pool"
        for v in renderer.batches[0].items
    )
    await client._cleanup_session(client.session_info)
    assert driver.close.quarantine_camera_pool == bool(fault)


@pytest.mark.asyncio
async def test_reused_services_start_new_pool_after_quarantining_prior_session(
    camera_services,
):
    connect, driver, renderer = camera_services
    expose, client = await connect()
    sensor = expose.sensor
    for service in (client, sensor):
        await service._close_connection()
        service.session_info = None

    driver_config = DriverSessionConfig(
        [], AABB(4.0, 2.0, 1.5), Pose.identity(), "clip"
    )
    sensor_config = SimpleNamespace(ego_mask_camera_logical_ids=[])
    broadcaster = AsyncMock()

    async with client.rollout_session("one", broadcaster, driver_config):
        async with sensor.rollout_session("one", broadcaster, sensor_config):
            await expose(10)
            renderer.lose_reply = True
            with pytest.raises(grpc.aio.AioRpcError):
                await expose(20)
    assert driver.close.session_uuid == "one"
    assert driver.close.quarantine_camera_pool

    renderer.lose_reply = False
    driver.pool_id = "another-pool"
    async with client.rollout_session("two", broadcaster, driver_config):
        async with sensor.rollout_session("two", broadcaster, sensor_config):
            await expose(30)
            second = driver.images[-1]
            assert second.session_uuid == "two"
            assert second.camera_image.image_reference == common.CameraBufferLease(
                ipc_session_id="another-pool", buffer_id=0, render_id=1
            )
    assert driver.close.session_uuid == "two"
    assert not driver.close.quarantine_camera_pool
