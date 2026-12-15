# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
A stub for defining simulation scenarios. For now a scenario is just a ground truth rig trajectory
to be followed for a given duration, after which the ego agent is given full control.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any, Self

import csaps
import numpy as np
from alpasim_grpc.v0.common_pb2 import AABB as ProtoAABB
from alpasim_utils.geometry import Pose, Trajectory
from alpasim_utils.vehicle_parameters import SingleTrackBicycleModelParameters

logger = logging.getLogger(__name__)


@dataclass
class VehicleConfig:
    """Vehicle bounding box in rig coordinates and optional dynamics calibration."""

    # Example sedan parameters.
    aabb_x_m: float = 5.393  # length
    aabb_y_m: float = 2.109  # width
    aabb_z_m: float = 1.503  # height

    # the _rig_ coordinate system used by drivesim places the origin "on the ground under the center of the rear axle"
    # Below is an offset to transform from DS _rig_ coordinates to DS _bbox_ coordinates which specify the center of
    # its rear bottom edge (NOT center of the bbox).
    # To get center of bbox further processing is necessary (see `rig_to_aabb_center`)
    aabb_x_offset_m: float = -1.3  # rig origin to bounding box rear (y-z) plane
    aabb_y_offset_m: float = 0.0
    aabb_z_offset_m: float = 0.0
    vehicle_model_parameters: SingleTrackBicycleModelParameters | None = None

    def rig_to_aabb_center(self) -> Pose:
        """Return the transform from the DS rig to the centre of the AABB.

        The rig origin is on the ground under the rear axle. The ``aabb_*_offset_m`` take it to
        the middle of the box's bottom rear edge, and half the box length and height from there
        to the box centre; there is no rotation.
        """
        return Pose(
            np.array(
                [
                    self.aabb_x_offset_m + self.aabb_x_m / 2,
                    self.aabb_y_offset_m,
                    self.aabb_z_offset_m + self.aabb_z_m / 2,
                ],
                dtype=np.float32,
            ),
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        )


@dataclass
class AABB:
    """
    We effectively duplicate the struct in grpc API because grpc.Message instances are awkward
    to use (fields can't be freely modified, etc)
    """

    x: float
    y: float
    z: float

    def to_grpc(self) -> ProtoAABB:
        return ProtoAABB(size_x=self.x, size_y=self.y, size_z=self.z)


@dataclass
class CameraId:
    logical_name: str
    trajectory_idx: int
    sequence_id: str
    unique_id: str

    @property
    def grpc_name(self) -> str:
        return f"{self.trajectory_idx}@{self.logical_name}"


@dataclass
class Rig:
    sequence_id: str
    trajectory: Trajectory
    camera_ids: list[CameraId]
    camera_frame_timestamps_us: dict[str, list[int]]
    camera_frame_ranges_us: dict[str, list[range]]
    world_to_nre: (
        np.ndarray
    )  # needed as long as cuboid tracks are exported in NRE coords
    vehicle_config: (
        VehicleConfig | None
    )  # ego configuration if available in usdz checkpoint

    @staticmethod
    def _parse_camera_frame_ranges(
        raw_timestamps: Any, unique_camera_id: str, sequence_id: str
    ) -> list[range]:
        if not isinstance(raw_timestamps, list):
            raise ValueError(
                f"Camera {unique_camera_id!r} in {sequence_id=} has malformed "
                "frame timestamps: expected a list."
            )

        frame_ranges_us: list[range] = []
        for frame_idx, raw_frame in enumerate(raw_timestamps):
            if (
                isinstance(raw_frame, list | tuple)
                and len(raw_frame) >= 2
                and isinstance(raw_frame[0], int)
                and isinstance(raw_frame[1], int)
            ):
                start_us = int(raw_frame[0])
                end_us = int(raw_frame[1])
            else:
                raise ValueError(
                    f"Camera {unique_camera_id!r} in {sequence_id=} has malformed "
                    f"frame timestamp at index {frame_idx}: {raw_frame!r}."
                )
            if end_us <= start_us:
                raise ValueError(
                    f"Camera {unique_camera_id!r} in {sequence_id=} has malformed "
                    f"frame timestamp at index {frame_idx}: end must be after start."
                )

            frame_ranges_us.append(range(start_us, end_us))

        return frame_ranges_us

    def first_camera_frame_ranges_us(
        self, camera_logical_ids: Iterable[str]
    ) -> dict[str, range]:
        """First recorded frame window for each configured logical camera."""
        first_frame_ranges_us: dict[str, range] = {}
        available_by_logical_id = {
            camera_id.logical_name: camera_id.unique_id for camera_id in self.camera_ids
        }

        for logical_id in camera_logical_ids:
            unique_id = available_by_logical_id.get(logical_id)
            if unique_id is None:
                available = ", ".join(sorted(available_by_logical_id))
                raise ValueError(
                    f"Configured camera {logical_id!r} is not present in rig "
                    f"{self.sequence_id!r}. Available cameras: {available}."
                )

            ranges_us = self.camera_frame_ranges_us.get(unique_id)
            if not ranges_us:
                raise ValueError(
                    f"Configured camera {logical_id!r} ({unique_id!r}) in rig "
                    f"{self.sequence_id!r} has no frame timestamps."
                )
            first_frame_ranges_us[logical_id] = ranges_us[0]

        if not first_frame_ranges_us:
            raise ValueError("At least one runtime camera must be configured.")

        return first_frame_ranges_us

    def first_camera_frame_end_us(self, camera_logical_ids: Iterable[str]) -> int:
        """Central first-frame shutter-close time for configured cameras.

        The earliest first-frame end is the rollout render anchor.  Individual
        per-camera ranges remain available via ``first_camera_frame_ranges_us``.
        """
        return min(
            frame_range.stop
            for frame_range in self.first_camera_frame_ranges_us(
                camera_logical_ids
            ).values()
        )

    def clip_start(self, offset_us: int) -> Self:
        """Return a copy with the first ``offset_us`` of the recording removed.

        Drops the ego-trajectory samples before ``trajectory start + offset_us``
        and every camera frame whose shutter opens before it, so the rest of the
        pipeline treats the clip as if it were that much shorter. Frames are cut
        by shutter-open because the renderer interpolates the sensor pose across
        the whole exposure window, which the trimmed trajectory cannot cover.
        """
        new_start_us = self.trajectory.time_range_us.start + offset_us
        trajectory = self.trajectory.clip(
            new_start_us, self.trajectory.time_range_us.stop
        )
        camera_frame_ranges_us = {
            unique_id: [r for r in ranges if r.start >= new_start_us]
            for unique_id, ranges in self.camera_frame_ranges_us.items()
        }
        camera_frame_timestamps_us = {
            unique_id: [r.stop for r in ranges]
            for unique_id, ranges in camera_frame_ranges_us.items()
        }
        return replace(
            self,
            trajectory=trajectory,
            camera_frame_ranges_us=camera_frame_ranges_us,
            camera_frame_timestamps_us=camera_frame_timestamps_us,
        )

    @classmethod
    def load_from_json(cls, json_str: str) -> list[Self]:
        """
        Loads all rig trajectories saved in a `rig_trajectories.json` file created by NRE
        """
        rig_json = json.loads(json_str)
        # Newer NuRec reconstructions name the world transform "world_to_nurec".
        transform_key = (
            "world_to_nurec" if "world_to_nurec" in rig_json else "world_to_nre"
        )
        world_to_nre = np.array(rig_json[transform_key]["matrix"])

        camera_calibrations = rig_json["camera_calibrations"]
        unique_camera_id_to_camera_id = {
            uci: camera_calibrations[uci]["logical_sensor_name"]
            for uci in camera_calibrations
        }

        rigs = []
        for trajectory_idx, rig_record in enumerate(rig_json["rig_trajectories"]):
            sequence_id: str = rig_record["sequence_id"]
            rig_timestamps_us = rig_record["T_rig_world_timestamps_us"]
            rig_poses = rig_record["T_rig_worlds"]

            if "cameras_frame_timestamps_us" not in rig_record:
                raise ValueError(
                    f"Missing cameras_frame_timestamps_us in rig trajectory for {sequence_id=}."
                )

            camera_frame_timestamps_us = {}
            camera_frame_ranges_us = {}
            camera_ids = []
            for (
                unique_camera_id,
                raw_timestamps,
            ) in rig_record["cameras_frame_timestamps_us"].items():
                if unique_camera_id not in unique_camera_id_to_camera_id:
                    raise ValueError(
                        f"Camera {unique_camera_id!r} in {sequence_id=} is missing "
                        "from camera_calibrations."
                    )

                id = CameraId(
                    logical_name=unique_camera_id_to_camera_id[unique_camera_id],
                    trajectory_idx=trajectory_idx,
                    sequence_id=sequence_id,
                    unique_id=unique_camera_id,
                )

                camera_ids.append(id)
                frame_ranges_us = cls._parse_camera_frame_ranges(
                    raw_timestamps, unique_camera_id, sequence_id
                )
                camera_frame_ranges_us[unique_camera_id] = frame_ranges_us
                camera_frame_timestamps_us[unique_camera_id] = [
                    frame_range.stop for frame_range in frame_ranges_us
                ]

            # parse vehicle config (bbox and ds_to_aabb transform) if available
            if "rig_bbox" not in rig_record:
                vehicle_config = None
                logger.warning(
                    f"rig_bbox not found in trajectory for {sequence_id=} - likely old artifact format. "
                    "Will apply user override or default."
                )
            elif (rig_bbox := rig_record["rig_bbox"]) is None:
                vehicle_config = None
                logger.info(
                    f"rig_bbox is null for {sequence_id=}. Will apply user override or default."
                )
            else:
                if not all(abs(rot_dim) < 1e-4 for rot_dim in rig_bbox["rot"]):
                    raise ValueError(f"Rig for {sequence_id=} is rotated.")

                off_x, off_y, off_z = rig_bbox["centroid"]
                dim_x, dim_y, dim_z = rig_bbox["dim"]

                # Recover the rear-bottom midpoint from NuRec's bbox centroid.
                # https://github.com/NVIDIA/NuRec/blob/ffce3667841691c7fe2ca763c5c10e2949c8ca0e/nurec/utils/ncore_utils.py#L89-L100
                vehicle_config = VehicleConfig(
                    aabb_x_m=dim_x,
                    aabb_y_m=dim_y,
                    aabb_z_m=dim_z,
                    aabb_x_offset_m=off_x - dim_x / 2,
                    aabb_y_offset_m=off_y,
                    aabb_z_offset_m=off_z - dim_z / 2,
                )

            # Convert SE3 matrices to list of Pose objects
            rig_poses_arr = np.array(rig_poses, dtype=np.float32)
            poses_list = [
                Pose.from_se3(rig_poses_arr[i]) for i in range(rig_poses_arr.shape[0])
            ]
            rigs.append(
                cls(
                    sequence_id=sequence_id,
                    trajectory=Trajectory.from_poses(
                        timestamps=np.array(rig_timestamps_us, dtype=np.uint64),
                        poses=poses_list,
                    ),
                    camera_ids=camera_ids,
                    camera_frame_timestamps_us=camera_frame_timestamps_us,
                    camera_frame_ranges_us=camera_frame_ranges_us,
                    world_to_nre=world_to_nre,
                    vehicle_config=vehicle_config,
                )
            )

        return rigs


@dataclass
class TrafficObject:
    track_id: str
    aabb: AABB
    trajectory: Trajectory
    is_static: bool
    label_class: str

    def clip_trajectory(self, start_us: int, end_us: int) -> TrafficObject:
        return replace(self, trajectory=self.trajectory.clip(start_us, end_us))


class TrafficObjects(dict[str, TrafficObject]):
    @classmethod
    def load_from_json(cls, json_str: str, smooth=True) -> dict[str, Self]:
        tracks_json = json.loads(json_str)

        objects_per_sequence = {}
        for sequence_id in tracks_json:  # for now there should only be one
            tracks_data = tracks_json[sequence_id]["tracks_data"]
            cuboids_dims = tracks_json[sequence_id]["cuboidtracks_data"]["cuboids_dims"]

            trajectories = {}
            for (
                track_id,
                track_label,
                track_flag,
                aabb_xyz,
                timestamps_us,
                poses_json,
            ) in zip(
                tracks_data["tracks_id"],
                tracks_data["tracks_label_class"],
                tracks_data["tracks_flags"],
                cuboids_dims,
                tracks_data["tracks_timestamps_us"],
                tracks_data["tracks_poses"],
            ):
                poses_np = np.array(poses_json, dtype=np.float32)  # [t, 7]
                positions = poses_np[..., :3]
                quaternions = poses_np[..., 3:]

                is_static = (
                    "CONTROLLABLE" not in track_flag
                )  # there can be multiple flags set

                timestamps_us_arr = np.array(timestamps_us, dtype=np.uint64)

                if smooth:
                    css = csaps.CubicSmoothingSpline(
                        timestamps_us_arr / 1e6,
                        positions.T,  # Expects time in last dimension
                        normalizedsmooth=True,
                    )
                    filtered_positions = css(timestamps_us_arr / 1e6).T

                    max_error = np.max(np.abs(filtered_positions - positions))
                    if max_error > 1.0:
                        logger.warning(
                            f"Max error in cubic spline approximation: {max_error:.6f} m for {track_id=}"
                        )
                    positions = filtered_positions.astype(np.float32)

                # Create list of Pose objects
                poses_list = [
                    Pose(positions[i], quaternions[i])
                    for i in range(len(timestamps_us_arr))
                ]

                trajectory = Trajectory.from_poses(
                    timestamps=timestamps_us_arr,
                    poses=poses_list,
                )

                trajectories[track_id] = TrafficObject(
                    track_id, AABB(*aabb_xyz), trajectory, is_static, track_label
                )

            objects_per_sequence[sequence_id] = cls(trajectories)

        return objects_per_sequence

    def clip_trajectories(
        self, start_us: int, end_us: int, exclude_empty: bool = False
    ) -> TrafficObjects:
        """
        Clips object trajectories to between `start_us` and `end_us` and returns a new TrafficObjects
        with the changes reflected. `exclude_empty` controls whether 0-length trajectories remain in
        the output or not.
        """
        clipped_objects = {}

        for key, traffic_object in self.items():
            clipped = traffic_object.clip_trajectory(start_us, end_us)

            if exclude_empty and clipped.trajectory.is_empty():
                continue

            clipped_objects[key] = clipped

        return TrafficObjects(**clipped_objects)

    def filter_short_trajectories(self, min_duration_us: int) -> TrafficObjects:
        """
        Return a new `TrafficObjects` containing only actors whose
        lifetime is at least `min_duration_us`.

        Args:
            min_duration_us: Required presence duration in micro-seconds.
        """
        filtered: dict[str, TrafficObject] = {}

        logger.info(f"Filtering traffic objects with min duration {min_duration_us} us")
        logger.info(f"Number of traffic objects before filtering: {len(self)}")

        for key, traffic_obj in self.items():
            lifetime_us = (
                traffic_obj.trajectory.time_range_us.stop
                - traffic_obj.trajectory.time_range_us.start
            )

            if lifetime_us >= min_duration_us:
                filtered[key] = traffic_obj

        logger.info(f"Number of traffic objects after filtering: {len(filtered)}")

        return TrafficObjects(**filtered)
