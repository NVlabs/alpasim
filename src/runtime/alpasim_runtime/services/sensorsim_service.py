# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Sensorsim service implementation."""

from __future__ import annotations

import logging
from asyncio import Lock
from collections.abc import Mapping
from functools import cache, partial
from ipaddress import ip_address
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Type, cast
from urllib.parse import urlsplit
from uuid import UUID

from alpasim_grpc.v0.common_pb2 import CameraBufferLease, Empty
from alpasim_grpc.v0.egodriver_pb2 import CameraBufferGrant, CameraBufferRequest
from alpasim_grpc.v0.logging_pb2 import LogEntry
from alpasim_grpc.v0.sensorsim_pb2 import (
    AggregatedRenderRequest,
    AggregatedRenderReturn,
    AvailableCamerasRequest,
    AvailableCamerasReturn,
    AvailableEgoMasksReturn,
    BatchCameraRenderRequest,
    BatchRGBRenderRequest,
    BatchRGBRenderReturn,
    BatchRGBRenderReturnItem,
    CameraRenderProduct,
    CameraRenderRequest,
    DynamicObject,
    EgoMaskId,
    ImageFormat,
    PosePair,
    RGBRenderRequest,
    RGBRenderReturn,
)
from alpasim_grpc.v0.sensorsim_pb2_grpc import SensorsimServiceStub
from alpasim_runtime.camera_catalog import CameraCatalog
from alpasim_runtime.config import SimulationConfig
from alpasim_runtime.errors import InvalidSceneError
from alpasim_runtime.services.service_base import ServiceBase, SessionInfo
from alpasim_runtime.services.session_configs import RendererSessionConfig
from alpasim_runtime.telemetry.rpc_wrapper import profiled_rpc_call
from alpasim_runtime.types import Clock, RuntimeCamera
from alpasim_utils.geometry import Pose, Trajectory, pose_to_grpc
from alpasim_utils.types import ImageWithMetadata

if TYPE_CHECKING:
    from alpasim_runtime.services.driver_service import DriverService

import grpc

logger = logging.getLogger(__name__)

WILDCARD_SCENE_ID = "*"
MAX_GRPC_MESSAGE_BYTES = 64 * 1024 * 1024
SENSORSIM_RETRY_DELAYS_S = (0.5, 2.0)
# NRE loads scene and renderer state lazily. Artifact-fetch races and a first-render
# backend wait exceeding NRE's server-side deadline both succeed once initialization
# finishes, so they are safe to retry.
SENSORSIM_TRANSIENT_ERROR_DETAILS = (
    "A load persistent id instruction was encountered",
    "Stopped waiting for backend",
)
# NRE blocks its entire gRPC server (no handshakes, no keepalive acks) for up
# to ~60s while JIT-compiling render kernels on a fresh process's first render.
# wait_for_ready=True queues RPCs until the channel connects instead of failing
# UNAVAILABLE; the deadline bounds the wait for genuinely dead renderers.
SENSORSIM_RPC_TIMEOUT_S = 300.0


@cache
def _local_boot_id() -> UUID:
    return UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def _validate_raw_placement(
    address: str, placement: CameraBufferGrant.Placement
) -> None:
    renderer = placement.renderer
    driver = placement.driver
    if (
        address != placement.renderer_address
        or renderer.linux_boot_id != driver.linux_boot_id
        or renderer.cuda_device_uuid != driver.cuda_device_uuid
        or len(renderer.cuda_device_uuid) != 16
        or not any(renderer.cuda_device_uuid)
    ):
        raise ValueError(
            "RAW CUDA IPC requires the selected renderer and driver to share a host and GPU"
        )
    try:
        boot_id = UUID(renderer.linux_boot_id)
    except ValueError as exc:
        raise ValueError("RAW CUDA IPC requires a valid Linux boot ID") from exc
    if not boot_id.int:
        raise ValueError("RAW CUDA IPC requires a valid Linux boot ID")

    # A loopback address selects a host relative to the caller.
    target = urlsplit(f"//{address}")
    host = target.hostname
    if (
        not host
        or not target.port
        or target.path
        or target.query
        or target.fragment
        or target.username is not None
    ):
        raise ValueError("RAW CUDA IPC requires a direct renderer host and port")
    try:
        loopback = ip_address(host).is_loopback
    except ValueError:
        loopback = host.rstrip(".") == "localhost"
    if loopback and boot_id != _local_boot_id():
        raise ValueError("RAW CUDA IPC loopback renderer is on a different host")


class SensorsimService(ServiceBase[SensorsimServiceStub]):
    """
    Sensorsim service implementation that handles both real and skip modes.

    Sensorsim is responsible for sensor simulation and image rendering.
    """

    def __init__(
        self,
        address: str,
        skip: bool,
        camera_catalog: CameraCatalog,
        artifact_paths: Mapping[str, str] | None = None,
        *,
        image_transport: DriverService | None = None,
    ):
        super().__init__(address, skip, artifact_paths)
        self._available_ego_masks: AvailableEgoMasksReturn | None = None
        self._available_ego_masks_lock = Lock()
        self._camera_catalog = camera_catalog
        self._image_transport = image_transport
        self._raw_render_lock = Lock()
        self._raw_pool: tuple[str, int] | None = None
        self._held_buffers: dict[int, int] = {}
        self._render_id = 0
        if image_transport is not None and (
            skip or not image_transport.image_transport_profile
        ):
            raise ValueError("Reference images require an admitted active driver")
        self._available_cameras: Dict[
            str, list[AvailableCamerasReturn.AvailableCamera]
        ] = {}
        self._available_cameras_locks: Dict[str, Lock] = {}

    async def _cleanup_session(self, session_info: SessionInfo) -> None:
        self._raw_pool = None
        self._held_buffers.clear()
        self._render_id = 0

    @property
    def stub_class(self) -> Type[SensorsimServiceStub]:
        return SensorsimServiceStub

    @property
    def channel_options(self) -> list[tuple[str, int]]:
        """Allow batched multi-camera images larger than gRPC's default."""
        return [
            ("grpc.max_receive_message_length", MAX_GRPC_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_GRPC_MESSAGE_BYTES),
        ]

    async def _sensorsim_rpc(
        self,
        method_name: str,
        stub_method: Any,
        request: Any,
        clip_id: str | None,
    ) -> Any:
        """Call a sensorsim RPC with the service's shared retry and timeout policy.

        Clip-bearing requests name the clip's artifact, which NRE loads on demand.
        """
        return await profiled_rpc_call(
            method_name,
            "sensorsim",
            stub_method,
            request,
            metadata=None if clip_id is None else self._scene_metadata(clip_id),
            retry_delays_s=SENSORSIM_RETRY_DELAYS_S,
            transient_error_details=SENSORSIM_TRANSIENT_ERROR_DETAILS,
            timeout=SENSORSIM_RPC_TIMEOUT_S,
            wait_for_ready=True,
        )

    def make_initial_render_event(self, **kwargs: Any) -> Any:
        """Create the initial sensorsim render event for a rollout."""
        from alpasim_runtime.events.camera import make_initial_sensorsim_render_event

        return make_initial_sensorsim_render_event(
            renderer_service=self,
            **kwargs,
        )

    def validate_timing_alignment(self, simulation_config: SimulationConfig) -> None:
        """Validate rollout timing against sensorsim's control-step cadence."""
        force_gt_duration_us = simulation_config.force_gt_duration_us
        control_timestep_us = simulation_config.control_timestep_us

        if force_gt_duration_us < 0:
            raise ValueError(
                f"force_gt_duration_us must be >= 0, got {force_gt_duration_us}."
            )
        if force_gt_duration_us == 0:
            return
        if force_gt_duration_us % control_timestep_us != 0:
            raise ValueError(
                f"force_gt_duration_us ({force_gt_duration_us}) "
                f"must be a multiple of control_timestep_us "
                f"({control_timestep_us}). "
                f"Non-divisible durations cause ambiguous policy start timing."
            )

    def required_policy_start_timestmap_us(
        self,
        render_start_timestamp_us: int,
    ) -> int:
        """Sensorsim can start policy at the first rendered frame."""
        return render_start_timestamp_us

    @staticmethod
    def _copy_available_cameras(
        cameras: list[AvailableCamerasReturn.AvailableCamera],
    ) -> list[AvailableCamerasReturn.AvailableCamera]:
        """Return a deep copy of the available cameras list."""
        copied = []
        for camera in cameras:
            camera_copy = AvailableCamerasReturn.AvailableCamera()
            camera_copy.CopyFrom(camera)
            copied.append(camera_copy)
        return copied

    async def get_available_cameras(
        self, clip_id: str
    ) -> list[AvailableCamerasReturn.AvailableCamera]:
        """Fetch available cameras for `clip_id`, skipping RPC in skip mode."""
        if self.skip:
            return []

        session_info = self._require_session_info()

        if clip_id in self._available_cameras:
            return self._copy_available_cameras(self._available_cameras[clip_id])

        lock = self._available_cameras_locks.setdefault(clip_id, Lock())
        async with lock:
            if clip_id not in self._available_cameras:
                request = AvailableCamerasRequest(scene_id=clip_id)
                await session_info.broadcaster.broadcast(
                    LogEntry(available_cameras_request=request)
                )

                logger.info(f"Requesting available cameras for {clip_id=}")
                response: AvailableCamerasReturn = await self._sensorsim_rpc(
                    "get_available_cameras",
                    self.stub.get_available_cameras,
                    request,
                    clip_id,
                )

                await session_info.broadcaster.broadcast(
                    LogEntry(available_cameras_return=response)
                )

                self._available_cameras[clip_id] = list(response.available_cameras)

        return self._copy_available_cameras(self._available_cameras[clip_id])

    async def get_available_ego_masks(self) -> AvailableEgoMasksReturn:
        """
        Get available ego masks.

        Returns an AvailableEgoMasksReturn containing the available ego masks.
        """
        if self.skip:
            return AvailableEgoMasksReturn()

        session_info = self._require_session_info()

        # Fast path: return cached value without acquiring lock
        if self._available_ego_masks is not None:
            return self._available_ego_masks

        async with self._available_ego_masks_lock:
            # Double-check after acquiring lock
            if self._available_ego_masks is not None:
                return self._available_ego_masks

            request = Empty()
            await session_info.broadcaster.broadcast(
                LogEntry(available_ego_masks_request=request)
            )

            self._available_ego_masks = await self._sensorsim_rpc(
                "get_available_ego_masks",
                self.stub.get_available_ego_masks,
                request,
                None,
            )

            await session_info.broadcaster.broadcast(
                LogEntry(available_ego_masks_return=self._available_ego_masks)
            )

            logger.info(
                f"Available ego masks: {self._available_ego_masks} "
                f"(session={session_info.uuid}, service_addr={self.address})"
            )

        return self._available_ego_masks

    @staticmethod
    def determine_ego_mask_id(
        available_ego_masks: AvailableEgoMasksReturn,
        camera_logical_id: str,
        ego_mask_rig_config_id: str | None,
        ego_mask_camera_logical_ids: list[str] | None,
    ) -> EgoMaskId | None:
        """
        Determine the ego mask ID for a given camera and rig configuration.
        Returns the ego mask ID if found, otherwise None.
        """
        if ego_mask_rig_config_id is None:
            return None

        if (
            ego_mask_camera_logical_ids is not None
            and camera_logical_id not in ego_mask_camera_logical_ids
        ):
            return None

        ego_mask_id = None
        for ego_mask_metadata in available_ego_masks.ego_mask_metadata:
            if (
                camera_logical_id == ego_mask_metadata.ego_mask_id.camera_logical_id
                and ego_mask_rig_config_id
                == ego_mask_metadata.ego_mask_id.rig_config_id
            ):
                ego_mask_id = ego_mask_metadata.ego_mask_id
                break

        return ego_mask_id

    def construct_rgb_render_request(
        self,
        ego_trajectory: Trajectory,
        traffic_trajectories: Dict[str, Trajectory],
        camera: RuntimeCamera,
        trigger: Clock.Trigger,
        clip_id: str,
        image_format: ImageFormat,
        ego_mask_id: str | None = None,
        *,
        raw: bool = False,
    ) -> RGBRenderRequest | CameraRenderRequest:
        """Construct the render request for a single camera trigger.

        Interpolates ego and traffic poses at the trigger's time range,
        resolves the camera definition from the catalog, and assembles the
        full render request including dynamic objects and ego mask.

        Args:
            ego_trajectory: Ego vehicle trajectory in local frame.
            traffic_trajectories: Mapping of track_id to traffic trajectories.
            camera: Camera to render from.
            trigger: Clock trigger defining the time range for rendering.
            clip_id: Clip ID for camera-definition lookup.
            image_format: Desired output image format.
            ego_mask_id: Optional ego mask identifier to include in the render.
            raw: Use the NRE camera-product wire contract for RAW IPC.
        """
        start_us = trigger.time_range_us.start
        end_us = trigger.time_range_us.stop

        def trajectory_to_pose_pair(
            trajectory: Trajectory, delta: Pose | None
        ) -> PosePair:
            """
            Interpolate pose between trigger start and end and package as PosePair.
            Optionally apply a delta transformation (such as rig_to_camera).
            """
            start_pose = trajectory.interpolate_pose(start_us)
            end_pose = trajectory.interpolate_pose(end_us)

            if delta is not None:
                start_pose = start_pose @ delta
                end_pose = end_pose @ delta

            return PosePair(
                start_pose=pose_to_grpc(start_pose),
                end_pose=pose_to_grpc(end_pose),
            )

        dynamic_objects = [
            DynamicObject(
                track_id=track_id,
                pose_pair=trajectory_to_pose_pair(track_traj, delta=None),
            )
            for track_id, track_traj in traffic_trajectories.items()
            if (
                start_us in track_traj.time_range_us
                and end_us in track_traj.time_range_us
            )
        ]

        definition = self._camera_catalog.get_camera_definition(
            clip_id, camera.logical_id
        )
        sensor_pose = trajectory_to_pose_pair(
            ego_trajectory,
            delta=definition.rig_to_camera,
        )

        request_type = CameraRenderRequest if raw else RGBRenderRequest
        return request_type(
            # SensorSim's wire schema names the clip ID scene_id.
            scene_id=clip_id,
            resolution_h=camera.render_resolution_hw[0],
            resolution_w=camera.render_resolution_hw[1],
            camera_intrinsics=definition.intrinsics,
            frame_start_us=start_us,
            frame_end_us=end_us,
            sensor_pose=sensor_pose,
            dynamic_objects=dynamic_objects,
            image_format=image_format,
            image_quality=95,
            insert_ego_mask=ego_mask_id is not None,
            ego_mask_id=ego_mask_id,
        )

    @staticmethod
    def _validate_rgb_metadata_matches_trigger(
        request: RGBRenderRequest | CameraRenderRequest,
        camera: RuntimeCamera,
        trigger: Clock.Trigger,
    ) -> None:
        expected_start_us = trigger.time_range_us.start
        expected_end_us = trigger.time_range_us.stop
        if (
            request.frame_start_us != expected_start_us
            or request.frame_end_us != expected_end_us
        ):
            raise RuntimeError(
                "RGB render request timing does not match camera trigger: "
                f"camera={camera.logical_id!r}, "
                f"request=[{request.frame_start_us}, {request.frame_end_us}), "
                f"trigger=[{expected_start_us}, {expected_end_us})."
            )

        request_camera_id = request.camera_intrinsics.logical_id
        if request_camera_id and request_camera_id != camera.logical_id:
            raise RuntimeError(
                "RGB render request camera does not match camera trigger: "
                f"request camera={request_camera_id!r}, "
                f"trigger camera={camera.logical_id!r}."
            )

    @staticmethod
    def _batch_return_to_images(
        items: list[BatchRGBRenderReturnItem],
        triggers_by_camera: dict[str, Clock.Trigger],
    ) -> list[ImageWithMetadata]:
        """Map a BatchRGBRenderReturn's items back to ImageWithMetadata.

        Validates NRE's response against the request: raises if any item failed,
        if an item names a camera we did not request, or if a requested camera is
        missing from the response. Timestamps come from the request-side triggers
        (NRE's RGBRenderReturn carries only image_bytes).
        """
        failures = [
            (item.camera_name, item.error_message) for item in items if not item.success
        ]
        if failures:
            detail = ", ".join(f"{name} ({msg})" for name, msg in failures)
            raise RuntimeError(f"batch_render_rgb failed for camera(s): {detail}")

        images: list[ImageWithMetadata] = []
        seen: set[str] = set()
        for item in items:
            trigger = triggers_by_camera.get(item.camera_name)
            if trigger is None:
                raise RuntimeError(
                    f"batch_render_rgb returned unknown camera "
                    f"'{item.camera_name}'; expected one of "
                    f"{sorted(triggers_by_camera)}"
                )
            if item.camera_name in seen:
                raise RuntimeError(
                    f"batch_render_rgb returned duplicate camera '{item.camera_name}'"
                )
            seen.add(item.camera_name)
            images.append(
                ImageWithMetadata(
                    start_timestamp_us=trigger.time_range_us.start,
                    end_timestamp_us=trigger.time_range_us.stop,
                    image_bytes=item.result.image_bytes,
                    camera_logical_id=item.camera_name,
                )
            )

        missing = set(triggers_by_camera) - seen
        if missing:
            raise RuntimeError(
                f"batch_render_rgb omitted requested camera(s): {sorted(missing)}"
            )
        return images

    async def batch_render(
        self,
        camera_triggers: list[tuple[RuntimeCamera, Clock.Trigger]],
        ego_trajectory: Trajectory,
        traffic_trajectories: Dict[str, Trajectory],
        clip_id: str,
        image_format: ImageFormat,
        ego_mask_rig_config_id: str | None = None,
    ) -> (list[ImageWithMetadata], bytes | None):
        """
        Render multiple RGB images from the given scene and trajectories in a
        single RPC. RAW IPC uses ``batch_render_camera``; inline images use
        ``batch_render_rgb``.

        Returns a tuple of (list[ImageWithMetadata], driver_data). NRE's
        ``BatchRGBRenderReturn`` carries no renderer->driver payload, so the
        second element is always ``None`` here; it is kept for signature
        compatibility with renderers that do provide one.
        """
        if self.skip:
            logger.info("Skip mode: sensorsim returning empty images")
            return (
                [
                    ImageWithMetadata(
                        start_timestamp_us=trigger.time_range_us.start,
                        end_timestamp_us=trigger.time_range_us.stop,
                        image_bytes=b"",
                        camera_logical_id=camera.logical_id,
                    )
                    for camera, trigger in camera_triggers
                ],
                None,
            )

        session_info = self._require_session_info()
        cfg = cast(RendererSessionConfig, session_info.session_config)
        available_ego_masks = await self.get_available_ego_masks()

        # camera_name -> trigger, to rebuild image metadata from the response
        # (NRE's RGBRenderReturn carries only image_bytes, no timestamps).
        triggers_by_camera: dict[str, Clock.Trigger] = {}
        raw = self._image_transport is not None
        request = BatchCameraRenderRequest() if raw else BatchRGBRenderRequest()

        for camera, trigger in camera_triggers:
            ego_mask_id = self.determine_ego_mask_id(
                available_ego_masks,
                camera.logical_id,
                ego_mask_rig_config_id,
                cfg.ego_mask_camera_logical_ids,
            )

            rgb_request = self.construct_rgb_render_request(
                ego_trajectory,
                traffic_trajectories,
                camera,
                trigger,
                clip_id,
                image_format,
                ego_mask_id,
                raw=raw,
            )
            if raw:
                self._validate_rgb_metadata_matches_trigger(
                    rgb_request, camera, trigger
                )
            request.items.add(camera_name=camera.logical_id, request=rgb_request)
            triggers_by_camera[camera.logical_id] = trigger

        if isinstance(request, BatchCameraRenderRequest):
            leases = await self._render_raw(request, session_info, clip_id=clip_id)
            return [
                ImageWithMetadata(
                    start_timestamp_us=trigger.time_range_us.start,
                    end_timestamp_us=trigger.time_range_us.stop,
                    image_bytes=b"",
                    camera_logical_id=camera.logical_id,
                    image_reference=lease,
                )
                for (camera, trigger), lease in zip(
                    camera_triggers, leases, strict=True
                )
            ], None

        await session_info.broadcaster.broadcast(LogEntry(batch_render_request=request))

        response: BatchRGBRenderReturn = await self._sensorsim_rpc(
            "batch_render_rgb",
            self.stub.batch_render_rgb,
            request,
            clip_id,
        )

        images_with_metadata = self._batch_return_to_images(
            response.items, triggers_by_camera
        )
        # NRE's BatchRGBRenderReturn carries no renderer->driver payload; second
        # element is None (kept for signature parity with renderers that do).
        return (images_with_metadata, None)

    async def aggregated_render(
        self,
        camera_triggers: list[tuple[RuntimeCamera, Clock.Trigger]],
        ego_trajectory: Trajectory,
        traffic_trajectories: Dict[str, Trajectory],
        clip_id: str,
        image_format: ImageFormat,
        ego_mask_rig_config_id: str | None = None,
    ) -> (list[ImageWithMetadata], bytes | None):
        """
        Render multiple RGB images from the given scene and trajectories.
        Returns a tuple containing a list of ImageWithMetadata containing the rendered images
        and optional driver data bytes (forwarded without processing to the driver).
        """
        if self._image_transport is not None:
            raise ValueError("RAW CUDA IPC requires NONE or BATCH_RENDER_RGB")
        session_info = self._require_session_info()
        cfg = cast(RendererSessionConfig, session_info.session_config)
        available_ego_masks = await self.get_available_ego_masks()

        request = AggregatedRenderRequest()

        for camera, trigger in camera_triggers:
            ego_mask_id = self.determine_ego_mask_id(
                available_ego_masks,
                camera.logical_id,
                ego_mask_rig_config_id,
                cfg.ego_mask_camera_logical_ids,
            )

            rgb_request = self.construct_rgb_render_request(
                ego_trajectory,
                traffic_trajectories,
                camera,
                trigger,
                clip_id,
                image_format,
                ego_mask_id,
            )
            request.rgb_requests.append(rgb_request)

        # TODO(mwatson): Add requests/handling for lidars
        await session_info.broadcaster.broadcast(
            LogEntry(aggregated_render_request=request)
        )

        response: AggregatedRenderReturn = await self._sensorsim_rpc(
            "render_aggregated",
            self.stub.render_aggregated,
            request,
            clip_id,
        )

        if len(response.rgb_returns) != len(camera_triggers):
            raise RuntimeError(
                f"sensorsim returned {len(response.rgb_returns)} rgb_returns "
                f"for {len(camera_triggers)} camera triggers"
            )

        images_with_metadata = []
        for rgb_return, rgb_request, (camera, trigger) in zip(
            response.rgb_returns,
            request.rgb_requests,
            camera_triggers,
        ):
            self._validate_rgb_metadata_matches_trigger(
                rgb_request,
                camera,
                trigger,
            )
            images_with_metadata.append(
                ImageWithMetadata(
                    start_timestamp_us=trigger.time_range_us.start,
                    end_timestamp_us=trigger.time_range_us.stop,
                    image_bytes=rgb_return.image_bytes,
                    camera_logical_id=camera.logical_id,
                )
            )

        return (images_with_metadata, response.driver_data)

    async def render(
        self,
        ego_trajectory: Trajectory,
        traffic_trajectories: Dict[str, Trajectory],
        camera: RuntimeCamera,
        trigger: Clock.Trigger,
        clip_id: str,
        image_format: ImageFormat,
        ego_mask_rig_config_id: str | None = None,
    ) -> ImageWithMetadata:
        """
        Render an RGB image from the given scene and trajectories.

        Returns an ImageWithMetadata containing the rendered image.
        """
        if self.skip:
            logger.info("Skip mode: sensorsim returning empty image")
            # Return empty image for skip mode
            return ImageWithMetadata(
                start_timestamp_us=trigger.time_range_us.start,
                end_timestamp_us=trigger.time_range_us.stop,
                image_bytes=b"",  # TODO: fill in with a placeholder image
                camera_logical_id=camera.logical_id,
            )

        session_info = self._require_session_info()
        cfg = cast(RendererSessionConfig, session_info.session_config)
        available_ego_masks = await self.get_available_ego_masks()
        ego_mask_id = self.determine_ego_mask_id(
            available_ego_masks,
            camera.logical_id,
            ego_mask_rig_config_id,
            cfg.ego_mask_camera_logical_ids,
        )

        request = self.construct_rgb_render_request(
            ego_trajectory,
            traffic_trajectories,
            camera,
            trigger,
            clip_id,
            image_format,
            ego_mask_id,
            raw=self._image_transport is not None,
        )

        if isinstance(request, CameraRenderRequest):
            self._validate_rgb_metadata_matches_trigger(request, camera, trigger)
            (reference,) = await self._render_raw(
                request, session_info, clip_id=clip_id, camera_id=camera.logical_id
            )
            return ImageWithMetadata(
                start_timestamp_us=trigger.time_range_us.start,
                end_timestamp_us=trigger.time_range_us.stop,
                image_bytes=b"",
                camera_logical_id=camera.logical_id,
                image_reference=reference,
            )

        await session_info.broadcaster.broadcast(LogEntry(render_request=request))
        response: RGBRenderReturn = await self._sensorsim_rpc(
            "render_rgb",
            self.stub.render_rgb,
            request,
            clip_id,
        )

        self._validate_rgb_metadata_matches_trigger(
            request,
            camera,
            trigger,
        )
        return ImageWithMetadata(
            start_timestamp_us=trigger.time_range_us.start,
            end_timestamp_us=trigger.time_range_us.stop,
            image_bytes=response.image_bytes,
            camera_logical_id=camera.logical_id,
        )

    async def _render_raw(
        self,
        request: CameraRenderRequest | BatchCameraRenderRequest,
        session: SessionInfo,
        *,
        clip_id: str,
        camera_id: str | None = None,
    ) -> list[CameraBufferLease]:
        driver = self._image_transport
        assert driver is not None
        if isinstance(request, BatchCameraRenderRequest):
            views = [(item.camera_name, item.request) for item in request.items]
        else:
            assert camera_id is not None
            views = [(camera_id, request)]
        names = [name for name, _ in views]
        if not names or len(set(names)) != len(names):
            raise ValueError("RAW exposure requires unique camera names")
        scene_metadata = self._scene_metadata(clip_id)

        async with self._raw_render_lock:
            with driver.camera_buffer_operation():
                admission = CameraBufferRequest(
                    session_uuid=session.uuid, renderer_address=self.address
                )
                for name, view in views:
                    self._render_id += 1
                    admission.views.add(
                        camera_id=name,
                        render_id=self._render_id,
                        frame_start_us=view.frame_start_us,
                        frame_end_us=view.frame_end_us,
                        width=view.resolution_w,
                        height=view.resolution_h,
                    )
                grant = await driver.prepare_camera_buffers(admission)
                _validate_raw_placement(self.address, grant.placement)
                pool = (grant.ipc_session_id, grant.buffer_count)
                if not all(pool) or (
                    self._raw_pool is not None and self._raw_pool != pool
                ):
                    raise ValueError("Invalid or changed camera buffer pool")
                self._raw_pool = pool
                if len(grant.releases) > len(views):
                    raise ValueError(
                        "Too many camera buffer releases for this exposure"
                    )
                for (_, view), release in zip(views, grant.releases):
                    if (
                        release.ipc_session_id != grant.ipc_session_id
                        or self._held_buffers.get(release.buffer_id)
                        != release.render_id
                    ):
                        raise ValueError(
                            "Driver released a foreign or stale camera buffer"
                        )
                    del self._held_buffers[release.buffer_id]
                    view.released_buffer_id = release.buffer_id
                if len(self._held_buffers) + len(views) > grant.buffer_count:
                    raise ValueError("Driver granted a full camera buffer pool")
                for _, view in views:
                    view.image_format = ImageFormat.RGB_UINT8_PLANAR
                    view.use_cuda_ipc = True
                    view.render_products[:] = [
                        CameraRenderProduct.CAMERA_RENDER_PRODUCT_COLOR
                    ]
                    view.ipc_session_id = grant.ipc_session_id

                if isinstance(request, BatchCameraRenderRequest):
                    method = "batch_render_camera"
                    render = self.stub.batch_render_camera
                    entry = LogEntry(batch_camera_render_request=request)
                else:
                    method = "render_camera"
                    render = self.stub.render_camera
                    entry = LogEntry(camera_render_request=request)
                await session.broadcaster.broadcast(entry)
                invoke = partial(
                    profiled_rpc_call,
                    method,
                    "sensorsim",
                    render,
                    request,
                    metadata=scene_metadata,
                    timeout=SENSORSIM_RPC_TIMEOUT_S,
                    wait_for_ready=True,
                )
                try:
                    reply = await invoke()
                except grpc.aio.AioRpcError as exc:
                    details = exc.details() or ""
                    # The server rejected this before entering the backend. A
                    # batch rolls back its unpublished reservations, but any
                    # releases in the original request may have been applied.
                    if (
                        grant.releases
                        or exc.code() != grpc.StatusCode.DEADLINE_EXCEEDED
                        or not details.startswith("Backend wait aborted: cache_key=")
                        or not details.endswith(" reason=SERVER_TIMEOUT")
                    ):
                        raise
                    logger.info(
                        "Retrying RAW %s after NRE backend wait: %s", method, details
                    )
                    reply = await invoke()

                if isinstance(request, BatchCameraRenderRequest):
                    by_name = {
                        item.camera_name: item.result
                        for item in reply.items
                        if item.success
                    }
                    if len(reply.items) != len(names) or by_name.keys() != set(names):
                        raise ValueError(
                            "Incomplete or invalid RAW batch_render_camera response"
                        )
                    results = [by_name[name] for name in names]
                else:
                    results = [reply]

                leases = []
                for view_info, result in zip(admission.views, results, strict=True):
                    outputs = result.camera_render_outputs
                    if len(outputs) != 1:
                        raise ValueError(
                            "RAW render must return exactly one camera output"
                        )
                    output = outputs[0]
                    slot = output.buffer_id
                    if (
                        output.render_product
                        != CameraRenderProduct.CAMERA_RENDER_PRODUCT_COLOR
                        or output.format != "rgb_uint8_planar"
                        or output.image_bytes
                        or output.image_width != view_info.width
                        or output.image_height != view_info.height
                        or slot >= grant.buffer_count
                        or slot in self._held_buffers
                    ):
                        raise ValueError(
                            "Renderer returned an invalid or still-held camera buffer"
                        )
                    self._held_buffers[slot] = view_info.render_id
                    leases.append(
                        CameraBufferLease(
                            ipc_session_id=grant.ipc_session_id,
                            buffer_id=slot,
                            render_id=view_info.render_id,
                        )
                    )
                return leases

    # -- Renderer session lifecycle hooks --------------------------------------

    async def _initialize_session(self, session_info: SessionInfo) -> None:
        """Initialize a sensorsim rollout session.

        Owns the sensorsim-specific camera discovery and camera catalog merge.
        Runs once per rollout, after the gRPC connection is open and before the
        event loop starts.

        Skip-mode handling matches pre-refactor behavior: callers (tests) that
        monkeypatch ``get_available_cameras`` can still populate camera
        definitions; callers that do not get the same empty-result failure
        mode as before at the first ``get_camera_definition`` lookup.
        """
        cfg = session_info.session_config
        if not isinstance(cfg, RendererSessionConfig):
            # Called without a RendererSessionConfig (direct-RPC tests, etc.).
            return

        clip_id = cfg.data_source.scene_id
        sensorsim_cameras = await self.get_available_cameras(clip_id)
        await self._camera_catalog.merge_local_and_sensorsim_cameras(
            clip_id, sensorsim_cameras
        )
        if not self.skip and cfg.ego_mask_rig_config_id is not None:
            available = await self.get_available_ego_masks()
            bank_masks = [
                mask.ego_mask_id
                for mask in available.ego_mask_metadata
                if mask.ego_mask_id.rig_config_id == cfg.ego_mask_rig_config_id
            ]
            if not bank_masks:
                raise InvalidSceneError(
                    clip_id,
                    f"Ego texture bank {cfg.ego_mask_rig_config_id!r} is not available "
                    "in the renderer catalog",
                )
            for camera_id in cfg.ego_mask_camera_logical_ids or []:
                matches = sum(
                    mask.camera_logical_id == camera_id for mask in bank_masks
                )
                if matches != 1:
                    raise InvalidSceneError(
                        clip_id,
                        f"Ego texture bank {cfg.ego_mask_rig_config_id!r} requires exactly "
                        f"one mask for camera {camera_id!r}; renderer returned {matches}",
                    )
