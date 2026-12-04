# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Arc-length geometry and the reference s-t curve of a logged track."""

from __future__ import annotations

import math

import numpy as np
import pytest
from alpasim_trafficsim.track_idm.track import Track
from alpasim_utils.geometry import Trajectory

DT_US = 100_000


def _trajectory(
    xy: list[tuple[float, float]], yaws: list[float] | None = None, *, t0_us: int = 0
) -> Trajectory:
    yaws = yaws or [0.0] * len(xy)
    timestamps_us = t0_us + DT_US * np.arange(len(xy), dtype=np.uint64)
    positions = np.array([[x, y, 0.0] for x, y in xy])
    quaternions = np.array(
        [[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)] for yaw in yaws]
    )
    return Trajectory(timestamps_us, positions, quaternions)


def test_arc_length_is_flat_while_stationary_and_poses_follow_the_path() -> None:
    along_x = [(float(i), 0.0) for i in range(11)]
    parked = [(10.0, 0.0)] * 5
    along_y = [(10.0, float(j)) for j in range(1, 11)]
    yaws = [0.0] * (len(along_x) + len(parked)) + [math.pi / 2] * len(along_y)
    track = Track(_trajectory(along_x + parked + along_y, yaws))

    assert track.length == pytest.approx(20.0)
    # Timestamps 1.0 s .. 1.5 s cover the parked stretch.
    assert track.s_ref(1_200_000) == pytest.approx(10.0)
    assert track.v_ref(1_200_000) == 0.0
    assert track.v_ref(500_000) == pytest.approx(10.0)

    x, y, _, yaw = track.pose_at_s(5.0)
    assert (x, y, yaw) == pytest.approx((5.0, 0.0, 0.0))
    x, y, _, yaw = track.pose_at_s(15.0)
    assert (x, y, yaw) == pytest.approx((10.0, 5.0, math.pi / 2))


def test_pose_yaw_interpolates_across_the_pi_wrap() -> None:
    track = Track(_trajectory([(0.0, 0.0), (-1.0, 0.0)], [3.0, -3.0]))
    _, _, _, yaw = track.pose_at_s(0.5)
    assert abs(yaw) == pytest.approx(math.pi)


def test_reference_extrapolates_past_the_log_end_at_the_last_slope() -> None:
    track = Track(_trajectory([(float(i), 0.0) for i in range(21)], t0_us=1_000_000))

    assert track.s_ref(500_000) == 0.0
    assert track.v_ref(500_000) == 0.0
    assert track.s_ref(2_000_000) == pytest.approx(10.0)
    assert track.s_ref(4_000_000) == pytest.approx(30.0)
    assert track.v_ref(4_000_000) == pytest.approx(10.0)
    np.testing.assert_allclose(
        track.s_ref(np.array([1_500_000, 3_500_000])), [5.0, 25.0]
    )
    # Poses stay on the track even where the reference has run past its end.
    x, _, _, _ = track.pose_at_s(track.s_ref(4_000_000))
    assert x == pytest.approx(20.0)


def test_reference_speed_switches_at_the_segment_start() -> None:
    xy = [(float(i), 0.0) for i in range(11)] + [(10.0, 0.0)] * 10
    track = Track(_trajectory(xy))

    assert track.v_ref(950_000) == pytest.approx(10.0)
    assert track.v_ref(1_000_000) == 0.0
