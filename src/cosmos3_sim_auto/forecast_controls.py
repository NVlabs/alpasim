# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Extrapolate local-frame poses for the unobserved tail of a Sim-Auto block."""

from collections.abc import Sequence

import numpy as np
from alpasim_grpc.v0 import common_pb2
from alpasim_grpc.v0 import video_model_pb2 as video
from scipy.spatial.transform import Rotation


def forecast_control_request(
    request: video.VideoChunkRequest, frame_count: int
) -> video.VideoChunkRequest:
    """Forecast the remainder of the block from the latest two poses.

    Extrapolate constant local-frame linear and angular velocity. Hold an actor
    at its latest pose if it has only one observation.

    Args:
        request: Executed rig and actor trajectories in the simulator's local frame.
        frame_count: Number of future control frames in the active block.

    Returns:
        A Ludus request at the same cadence for the rig and actors present at the
        last executed timestamp.
    """
    rig_poses = request.rig_trajectory.poses
    end_us = rig_poses[-1].timestamp_us
    interval_us = end_us - rig_poses[-2].timestamp_us
    timestamps_us = [
        end_us + index * interval_us for index in range(1, frame_count + 1)
    ]
    forecast = video.VideoChunkRequest(session_id=request.session_id)
    forecast.rig_trajectory.poses.extend(_extrapolate_poses(rig_poses, timestamps_us))
    for actor in request.dynamic_state.actors:
        observed = [
            pose for pose in actor.trajectory.poses if pose.timestamp_us <= end_us
        ]
        if not observed or observed[-1].timestamp_us != end_us:
            continue
        predicted = forecast.dynamic_state.actors.add(
            class_id=actor.class_id, bbox_dims=actor.bbox_dims
        )
        predicted.trajectory.poses.extend(_extrapolate_poses(observed, timestamps_us))
    return forecast


def _extrapolate_poses(
    poses: Sequence[common_pb2.PoseAtTime], timestamps_us: Sequence[int]
) -> list[common_pb2.PoseAtTime]:
    """Continue the last translation and rotation increments in the local frame."""
    latest = poses[-1]
    if len(poses) == 1:
        return [
            common_pb2.PoseAtTime(timestamp_us=timestamp_us, pose=latest.pose)
            for timestamp_us in timestamps_us
        ]
    previous = poses[-2]
    interval_us = latest.timestamp_us - previous.timestamp_us
    if interval_us <= 0:
        raise ValueError("Pose timestamps must increase for motion forecasting")
    positions_local = np.array(
        [
            [sample.pose.vec.x, sample.pose.vec.y, sample.pose.vec.z]
            for sample in (previous, latest)
        ]
    )
    rotations_local_to_body = Rotation.from_quat(
        [
            [
                sample.pose.quat.x,
                sample.pose.quat.y,
                sample.pose.quat.z,
                sample.pose.quat.w,
            ]
            for sample in (previous, latest)
        ]
    )
    increments = np.array(
        [(stamp - latest.timestamp_us) / interval_us for stamp in timestamps_us]
    )
    displacement_local = positions_local[1] - positions_local[0]
    predicted_positions_local = (
        positions_local[1] + increments[:, None] * displacement_local
    )
    angular_increment_local = (
        rotations_local_to_body[1] * rotations_local_to_body[0].inv()
    ).as_rotvec()
    predicted_quaternions = (
        Rotation.from_rotvec(increments[:, None] * angular_increment_local)
        * rotations_local_to_body[1]
    ).as_quat()
    return [
        common_pb2.PoseAtTime(
            timestamp_us=timestamp_us,
            pose=common_pb2.Pose(
                vec=common_pb2.Vec3(x=x, y=y, z=z),
                quat=common_pb2.Quat(x=qx, y=qy, z=qz, w=qw),
            ),
        )
        for timestamp_us, (x, y, z), (qx, qy, qz, qw) in zip(
            timestamps_us,
            predicted_positions_local,
            predicted_quaternions,
            strict=True,
        )
    ]
