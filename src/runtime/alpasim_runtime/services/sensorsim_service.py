# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Sensorsim service implementation."""

from __future__ import annotations

import logging
from asyncio import Lock
from collections.abc import Mapping
from typing import Any, Dict, Type, cast

from alpasim_grpc.v0.common_pb2 import Empty
from alpasim_grpc.v0.logging_pb2 import LogEntry
from alpasim_grpc.v0.sensorsim_pb2 import (
    AggregatedRenderRequest,
    AggregatedRenderReturn,
    AvailableCamerasRequest,
    AvailableCamerasReturn,
    AvailableEgoMasksReturn,
    BatchRGBRenderRequest,
    BatchRGBRenderRequestItem,
    BatchRGBRenderReturn,
    BatchRGBRenderReturnItem,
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
    ):
        super().__init__(address, skip, artifact_paths)
        self._available_ego_masks: AvailableEgoMasksReturn | None = None
        self._available_ego_masks_lock = Lock()
        self._camera_catalog = camera_catalog
        self._available_cameras: Dict[
            str, list[AvailableCamerasReturn.AvailableCamera]
        ] = {}
        self._available_cameras_locks: Dict[str, Lock] = {}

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
    ) -> RGBRenderRequest:
        """Construct an RGBRenderRequest for a single camera trigger.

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

        return RGBRenderRequest(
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
        request: RGBRenderRequest,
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
        single ``batch_render_rgb`` RPC (NRE's batched contract).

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
        request = BatchRGBRenderRequest()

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
            request.items.append(
                BatchRGBRenderRequestItem(
                    camera_name=camera.logical_id, request=rgb_request
                )
            )
            triggers_by_camera[camera.logical_id] = trigger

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
