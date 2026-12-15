# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Driver service implementation."""

from __future__ import annotations

import logging
import random
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Type

import numpy as np
from alpasim_grpc.v0.common_pb2 import ActuationCommands, DynamicState
from alpasim_grpc.v0.egodriver_pb2 import (
    CameraBufferGrant,
    CameraBufferRequest,
    DriveRequest,
    DriveResponse,
    DriveSessionCloseRequest,
    DriveSessionRequest,
    GroundTruth,
    GroundTruthRequest,
    NavigationInstruction,
    RolloutCameraImage,
    RolloutEgoTrajectory,
    RouteRequest,
    VectorizedObservation,
)
from alpasim_grpc.v0.egodriver_pb2_grpc import EgodriverServiceStub
from alpasim_grpc.v0.logging_pb2 import LogEntry
from alpasim_runtime.image_transport import validate_image_transport
from alpasim_runtime.nav_route import NavInstruction, NavStatus
from alpasim_runtime.services.service_base import ServiceBase, SessionInfo
from alpasim_runtime.services.session_configs import DriverSessionConfig
from alpasim_runtime.telemetry.rpc_wrapper import profiled_rpc_call
from alpasim_utils.actuation import validate_actuation_commands
from alpasim_utils.geometry import (
    Polyline,
    Pose,
    Trajectory,
    polyline_to_grpc_route,
    pose_to_grpc,
    trajectory_from_grpc,
    trajectory_to_grpc,
)
from alpasim_utils.types import ImageWithMetadata

logger = logging.getLogger(__name__)

_NAV_STATUS_TO_PROTO: dict[
    NavStatus, NavigationInstruction.DebugInfo.Status.ValueType
] = {
    NavStatus.UPCOMING: NavigationInstruction.DebugInfo.UPCOMING,
    NavStatus.ACTIVE: NavigationInstruction.DebugInfo.ACTIVE,
    NavStatus.OUTSIDE_HORIZON: NavigationInstruction.DebugInfo.OUTSIDE_HORIZON,
    NavStatus.ROUTE_COMPLETE: NavigationInstruction.DebugInfo.ROUTE_COMPLETE,
    NavStatus.UNAVAILABLE: NavigationInstruction.DebugInfo.STATUS_UNSPECIFIED,
}


def nav_instruction_to_grpc(
    instruction: NavInstruction, timestamp_us: int, session_uuid: str
) -> NavigationInstruction:
    """The driver-facing text plus simulator-side diagnostics under ``debug_info``."""
    return NavigationInstruction(
        session_uuid=session_uuid,
        timestamp_us=timestamp_us,
        instruction_text=instruction.instruction_text,
        debug_info=NavigationInstruction.DebugInfo(
            status=_NAV_STATUS_TO_PROTO[instruction.status],
            remaining_distance_m=instruction.remaining_distance_m,
            route_offset_m=instruction.route_offset_m,
        ),
    )


class DriverService(ServiceBase[EgodriverServiceStub]):
    """
    Service for interacting with the autonomous driving policy.

    This service handles communication with the driver model, including
    submitting sensor observations and receiving driving decisions.
    """

    def __init__(
        self, address: str, skip: bool = False, *, image_transport_profile: str = ""
    ) -> None:
        super().__init__(address=address, skip=skip)
        self.image_transport_profile = validate_image_transport(image_transport_profile)
        self._quarantine_pool = False
        self._pending_buffer_operations = 0
        if self.image_transport_profile and skip:
            raise ValueError("Reference transport cannot skip its driver")

    @property
    def stub_class(self) -> Type[EgodriverServiceStub]:
        return EgodriverServiceStub

    async def _initialize_session(self, session_info: SessionInfo) -> None:
        """Initialize driver session after gRPC connection is established."""
        self._quarantine_pool = False
        cfg = session_info.session_config
        if not isinstance(cfg, DriverSessionConfig):
            raise TypeError(
                "DriverService._initialize_session requires a DriverSessionConfig "
                f"via session_config, got {type(cfg).__name__}."
            )

        scene_key = cfg.scene_key
        sensorsim_cameras = cfg.sensorsim_cameras

        rollout_spec = DriveSessionRequest.RolloutSpec(
            vehicle=DriveSessionRequest.RolloutSpec.VehicleDefinition(
                available_cameras=sensorsim_cameras,
                bounding_box=cfg.ego_aabb.to_grpc(),
                rig_to_bounding_box=pose_to_grpc(cfg.rig_to_ego_aabb),
                vehicle_model_params=(
                    cfg.vehicle_model_parameters.to_grpc()
                    if cfg.vehicle_model_parameters is not None
                    else None
                ),
            ),
        )

        request = DriveSessionRequest(
            session_uuid=session_info.uuid,
            random_seed=(
                cfg.random_seed
                if cfg.random_seed is not None
                else random.randint(0, 2**32 - 1)
            ),
            # EgoDriver's wire schema names the debug identity scene_id.
            debug_info=DriveSessionRequest.DebugInfo(scene_id=scene_key),
            rollout_spec=rollout_spec,
            image_transport_profile=self.image_transport_profile,
        )

        await session_info.broadcaster.broadcast(
            LogEntry(driver_session_request=request)
        )

        if self.skip:
            return

        await profiled_rpc_call(
            "start_session", "driver", self.stub.start_session, request
        )

    @contextmanager
    def camera_buffer_operation(self) -> Iterator[None]:
        """An ambiguous grant, render or observation quarantines this pool."""
        if self._quarantine_pool:
            raise RuntimeError(
                "Previous camera buffer operation has an unknown outcome"
            )
        self._pending_buffer_operations += 1
        try:
            yield
        except BaseException:
            self._quarantine_pool = True
            raise
        finally:
            self._pending_buffer_operations -= 1

    async def prepare_camera_buffers(
        self, request: CameraBufferRequest
    ) -> CameraBufferGrant:
        """Ask the owner for capacity and a completed release for this exposure."""
        if (
            not self.image_transport_profile
            or request.session_uuid != self._require_session_info().uuid
        ):
            raise ValueError(
                "Camera buffer request outside the admitted driver session"
            )
        return await profiled_rpc_call(
            "prepare_camera_buffers",
            "driver",
            self.stub.prepare_camera_buffers,
            request,
            timeout=30,
        )

    async def _cleanup_session(self, session_info: SessionInfo) -> None:
        """Clean up driver session."""
        if self.skip:
            return

        close_request = DriveSessionCloseRequest(
            session_uuid=session_info.uuid,
            quarantine_camera_pool=self._quarantine_pool
            or self._pending_buffer_operations > 0,
        )
        await profiled_rpc_call(
            "close_session", "driver", self.stub.close_session, close_request
        )

    async def submit_image(self, image: ImageWithMetadata) -> None:
        """Submit an image observation for the current session."""
        session_info = self._require_session_info()
        if image.image_reference is not None and image.image_bytes:
            raise ValueError(
                "image bytes and a storage reference are mutually exclusive"
            )
        if (image.image_reference is not None) != bool(self.image_transport_profile):
            raise ValueError("Camera image does not match the admitted transport")
        request = RolloutCameraImage(
            session_uuid=session_info.uuid,
            camera_image=RolloutCameraImage.CameraImage(
                frame_start_us=image.start_timestamp_us,
                frame_end_us=image.end_timestamp_us,
                image_bytes=image.image_bytes,
                logical_id=image.camera_logical_id,
            ),
        )

        if image.image_reference is not None:
            request.camera_image.image_reference.CopyFrom(image.image_reference)

        with (
            self.camera_buffer_operation()
            if image.image_reference is not None
            else nullcontext()
        ):
            await session_info.broadcaster.broadcast(
                LogEntry(driver_camera_image=request)
            )

            if self.skip:
                return

            await profiled_rpc_call(
                "submit_image_observation",
                "driver",
                self.stub.submit_image_observation,
                request,
            )

    async def submit_trajectory(
        self,
        trajectory: Trajectory,
        dynamic_states_in_rig: list[DynamicState],
    ) -> None:
        """Submit an egomotion trajectory for the current session.

        Args:
            trajectory: The estimated ego trajectory.
            dynamic_states_in_rig: Estimated dynamic states (velocities, accelerations)
                resolved in the rig frame, one per pose in the trajectory.
        """
        session_info = self._require_session_info()
        request = RolloutEgoTrajectory(
            session_uuid=session_info.uuid,
            trajectory=trajectory_to_grpc(trajectory),
            dynamic_states=dynamic_states_in_rig,
        )

        await session_info.broadcaster.broadcast(
            LogEntry(driver_ego_trajectory=request)
        )

        if self.skip:
            return

        await profiled_rpc_call(
            "submit_egomotion_observation",
            "driver",
            self.stub.submit_egomotion_observation,
            request,
        )

    async def submit_route(
        self, timestamp_us: int, route_polyline_in_rig: Polyline
    ) -> None:
        """Submit a route for the current session."""
        session_info = self._require_session_info()
        # Convert the route polyline to gRPC Route format
        grpc_route = polyline_to_grpc_route(route_polyline_in_rig, timestamp_us)

        request = RouteRequest(
            session_uuid=session_info.uuid,
            route=grpc_route,
        )

        await session_info.broadcaster.broadcast(LogEntry(route_request=request))

        if self.skip:
            return

        await profiled_rpc_call(
            "submit_route", "driver", self.stub.submit_route, request
        )

    async def submit_vectorized_observation(
        self, observation: VectorizedObservation
    ) -> None:
        """Submit physical ego-frame map vectors and causal obstacle histories."""
        session_info = self._require_session_info()
        request = VectorizedObservation()
        request.CopyFrom(observation)
        request.session_uuid = session_info.uuid
        await session_info.broadcaster.broadcast(
            LogEntry(vectorized_observation=request)
        )

        if self.skip:
            return

        await profiled_rpc_call(
            "submit_vectorized_observation",
            "driver",
            self.stub.submit_vectorized_observation,
            request,
        )

    async def submit_navigation(
        self, timestamp_us: int, instruction: NavInstruction
    ) -> None:
        """Submit the navigation instruction valid at ``timestamp_us``."""
        session_info = self._require_session_info()
        request = nav_instruction_to_grpc(instruction, timestamp_us, session_info.uuid)

        await session_info.broadcaster.broadcast(
            LogEntry(navigation_instruction=request)
        )

        if self.skip:
            return

        await profiled_rpc_call(
            "submit_navigation", "driver", self.stub.submit_navigation, request
        )

    async def submit_recording_ground_truth(
        self, timestamp_us: int, trajectory: Trajectory
    ) -> None:
        """Submit ground truth from recording for the current session."""
        session_info = self._require_session_info()
        request = GroundTruthRequest(
            session_uuid=session_info.uuid,
            ground_truth=GroundTruth(
                timestamp_us=timestamp_us,
                trajectory=trajectory_to_grpc(trajectory),
            ),
        )

        await session_info.broadcaster.broadcast(LogEntry(ground_truth_request=request))

        if self.skip:
            return

        await profiled_rpc_call(
            "submit_recording_ground_truth",
            "driver",
            self.stub.submit_recording_ground_truth,
            request,
        )

    async def drive(
        self, time_now_us: int, time_query_us: int, renderer_data: bytes | None
    ) -> tuple[Trajectory | ActuationCommands, bool]:
        """Request a drive decision for the current session.

        Returns:
            Selected command and termination flag. Termination needs no command.
        """
        session_info = self._require_session_info()
        request = DriveRequest(
            session_uuid=session_info.uuid,
            time_now_us=time_now_us,
            time_query_us=time_query_us,
            renderer_data=renderer_data or b"",
        )

        await session_info.broadcaster.broadcast(LogEntry(driver_request=request))

        if self.skip:
            # Create a trajectory response with multiple future timestamps.
            # This enables plan_deviation scorer to compute metrics by comparing
            # overlapping timestamps between consecutive drive calls.

            # Generate timestamps extending 5 seconds into the future at 100ms intervals
            num_points = 50
            interval_us = 100_000  # 100ms
            timestamps = np.array(
                [time_now_us + i * interval_us for i in range(num_points)],
                dtype=np.uint64,
            )

            # Create poses - simple straight-line trajectory moving forward
            poses = [
                Pose(
                    position=np.array(
                        [i * 0.5, 0.0, 0.0], dtype=np.float32
                    ),  # 0.5m per step = 5m/s
                    quaternion=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                )
                for i in range(num_points)
            ]

            trajectory = Trajectory.from_poses(
                timestamps=timestamps,
                poses=poses,
            )
            response = DriveResponse(
                trajectory=trajectory_to_grpc(trajectory),
            )
        else:
            response = await profiled_rpc_call(
                "drive", "driver", self.stub.drive, request
            )

        await session_info.broadcaster.broadcast(LogEntry(driver_return=response))

        if response.terminate_session:
            return Trajectory.create_empty(), True
        command = response.WhichOneof("command")
        if command == "actuation_commands":
            validate_actuation_commands(
                response.actuation_commands, time_now_us, time_query_us
            )
            return response.actuation_commands, False
        elif command == "trajectory":
            return trajectory_from_grpc(response.trajectory), False
        else:
            raise ValueError(
                "Driver response must select a trajectory or actuation command"
            )
