# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Rasterize AlpaSim map and actor controls in the FlashDreams environment.

Cosmos runs in its own Python environment. This sidecar reuses the FlashDreams
camera calibration and Ludus renderer and returns lossless control images.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

import torch
from omnidreams.conditioning.renderer import LudusRenderer
from omnidreams.conditioning.world_scenario.ftheta import FThetaCamera
from omnidreams.grpc.protos import common_pb2
from omnidreams.grpc.protos import video_model_pb2 as video
from omnidreams.grpc.protos import video_model_pb2_grpc
from omnidreams.grpc.server import _api_version_from_version_id, _omnidreams_version_id
from omnidreams.grpc.utils import (
    camera_spec_to_ftheta,
    compute_camera_poses_from_rig,
    dynamic_state_to_ludus_cube_pool,
    encode_image,
    load_static_world_from_zip_bytes,
    parse_rig_to_camera_transforms,
    proto_to_dict,
    trajectory_to_camera_poses,
)

import grpc

logger = logging.getLogger(__name__)


@dataclass
class _ControlSession:
    """Own a calibrated map renderer and its idle/closing state."""

    renderer: LudusRenderer
    transforms: dict[str, torch.Tensor]
    last_activity_s: float
    closing: bool = False


class ControlService(video_model_pb2_grpc.WorldModelServiceServicer):
    """Rasterize calibrated controls for arbitrary block lengths."""

    def __init__(self, size: tuple[int, int]) -> None:
        """Initialize session storage for the requested control grid.

        Args:
            size: Control image width and height in pixels.
        """
        self.size = size
        self.sessions: dict[str, _ControlSession] = {}

    def get_version(
        self, request: common_pb2.Empty, context: grpc.ServicerContext
    ) -> common_pb2.VersionId:
        """Report the FlashDreams wire protocol version.

        Args:
            request: Empty version query.
            context: gRPC call context.

        Returns:
            The upstream service and API version identifiers.
        """
        version = _omnidreams_version_id()
        return common_pb2.VersionId(
            version_id=version, grpc_api_version=_api_version_from_version_id(version)
        )

    def start_session(
        self, request: video.SessionRequest, context: grpc.ServicerContext
    ) -> video.SessionId:
        """Load the map and calibrated rig for one rollout.

        Args:
            request: Static map, camera intrinsics and rig-to-camera transforms.
            context: gRPC call context for invalid calibration input.

        Returns:
            A handle for subsequent control and teardown requests.
        """
        names = [spec.logical_id for spec in request.camera_specs]
        if (
            not names
            or len(names) != len(set(names))
            or len(names) != len(request.rig_to_camera)
        ):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "Expected unique cameras and extrinsics",
            )

        width, height = self.size
        scene = load_static_world_from_zip_bytes(
            request.static_world_map.hdmap_parquets,
            camera_names=names,
            target_resolution_hw=(height, width),
            include_dynamic_obstacles=False,
        )
        cameras: dict[str, FThetaCamera] = {}
        for spec in request.camera_specs:
            calibration: FThetaCamera = camera_spec_to_ftheta(proto_to_dict(spec))
            calibration.rescale(
                ratio_h=height / calibration.height, ratio_w=width / calibration.width
            )
            cameras[spec.logical_id] = calibration
        renderer = LudusRenderer(scene_data=scene, camera_models=cameras)
        transforms = parse_rig_to_camera_transforms(request.rig_to_camera, names)
        session_id = str(uuid4())
        self.sessions[session_id] = _ControlSession(
            renderer=renderer,
            transforms={
                name: torch.tensor(transforms[name], device="cuda") for name in names
            },
            last_activity_s=monotonic(),
        )
        return video.SessionId(session_id=session_id)

    def render_video_chunk(
        self, request: video.VideoChunkRequest, context: grpc.ServicerContext
    ) -> video.VideoChunkReturn:
        """Render the calibrated map and actor boxes at the requested timestamps.

        Args:
            request: A rollout handle and local-frame rig and actor trajectories.
            context: gRPC call context for unknown rollout handles.

        Returns:
            Lossless control images in camera and request-time order.
        """
        session = self.sessions.get(request.session_id.session_id)
        if session is None:
            context.abort(grpc.StatusCode.NOT_FOUND, "Unknown control session")
        if session.closing:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION, "Control session is closing"
            )
        renderer, transforms = session.renderer, session.transforms
        trajectory = proto_to_dict(request.rig_trajectory)["poses"]
        poses_rig_local_array, timestamps = trajectory_to_camera_poses(trajectory)
        poses_rig_local = torch.as_tensor(poses_rig_local_array, device="cuda")
        poses_camera_local = {
            name: compute_camera_poses_from_rig(poses_rig_local, transform)
            for name, transform in transforms.items()
        }
        actors = dynamic_state_to_ludus_cube_pool(
            proto_to_dict(request.dynamic_state),
            timestamps,
            device=torch.device("cuda:0"),
        )
        frames = (
            renderer.render_all_frames_and_cameras(
                list(transforms),
                poses_camera_local,
                timestamps,
                dynamic_actor_pool=actors,
            )
            .permute(0, 1, 3, 4, 2)
            .cpu()
            .numpy()
        )
        response = video.VideoChunkReturn(
            camera_outputs=[
                video.CameraOutput(
                    camera_logical_id=name,
                    hdmap_condition_frames=[
                        video.Image(data=encode_image(frame, "PNG"), format=video.PNG)
                        for frame in images
                    ],
                )
                for name, images in zip(transforms, frames, strict=True)
            ]
        )

        session.last_activity_s = monotonic()
        return response

    def _close(self, session_id: str) -> None:
        """Release a renderer, retaining failed cleanup for the next sweep."""
        session = self.sessions.get(session_id)
        if session is None:
            return
        session.closing = True
        session.renderer.cleanup()
        del self.sessions[session_id]

    def reap_idle_sessions(self) -> None:
        """Reclaim sessions idle for ten minutes on the rendering executor."""
        cutoff = monotonic() - 600
        for session_id, session in list(self.sessions.items()):
            if session.closing or session.last_activity_s <= cutoff:
                try:
                    self._close(session_id)
                except Exception:
                    logger.exception("Ludus cleanup failed for session %s", session_id)

    def close_session(
        self, request: video.SessionCloseRequest, context: grpc.ServicerContext
    ) -> common_pb2.Empty:
        """Release the map renderer for a rollout.

        Args:
            request: Handle of the rollout to close.
            context: gRPC call context.

        Returns:
            An acknowledgement, including when the rollout was already closed.
        """
        self._close(request.session_id)
        return common_pb2.Empty()


def main() -> None:
    """Run the Ludus gRPC process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True, help="Private Unix socket address")
    parser.add_argument("--resolution", choices=("480p", "720p"), required=True)
    args = parser.parse_args()
    if not args.listen.startswith("unix:/"):
        parser.error("--listen requires an absolute Unix socket address")
    size = (832, 480) if args.resolution == "480p" else (1280, 720)
    service = ControlService(size)
    with ThreadPoolExecutor(max_workers=1) as executor:
        server = grpc.server(
            executor,
            options=(
                ("grpc.max_send_message_length", 128 << 20),
                ("grpc.max_receive_message_length", 128 << 20),
            ),
        )
        video_model_pb2_grpc.add_WorldModelServiceServicer_to_server(service, server)
        server.add_insecure_port(args.listen)
        server.start()
        while server.wait_for_termination(timeout=30):
            executor.submit(service.reap_idle_sessions).result()


if __name__ == "__main__":
    main()
