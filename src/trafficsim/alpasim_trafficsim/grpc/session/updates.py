# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Merging trajectory updates into a session's closed-loop trajectory history."""

from alpasim_utils.geometry import Trajectory, trajectory_from_grpc


def merge_trajectory(
    trajectories: dict[str, Trajectory],
    *,
    object_id: str,
    trajectory: Trajectory,
) -> None:
    object_id = str(object_id)
    if trajectory.is_empty():
        return
    target = trajectories.get(object_id)
    if target is None:
        trajectories[object_id] = trajectory.clone()
        return

    first_incoming_ts_us = int(trajectory.timestamps_us[0])
    retained_target = target.filter(target.timestamps_us < first_incoming_ts_us)
    trajectories[object_id] = retained_target.append(trajectory)


def merge_object_trajectory_updates(
    trajectories: dict[str, Trajectory],
    updates,
) -> None:
    """Merge object trajectory updates into an existing trajectory history.

    Args:
        trajectories: Input/output mapping updated in place.
        updates: Input trajectory updates to merge.
    """
    for update in updates:
        merge_trajectory(
            trajectories,
            object_id=str(update.object_id),
            trajectory=trajectory_from_grpc(update.trajectory),
        )
