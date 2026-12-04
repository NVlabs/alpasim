# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Logged track of one object: arc-length geometry and the reference s-t curve."""

from __future__ import annotations

import numpy as np
from alpasim_utils.geometry import Trajectory


class Track:
    """The xy polyline of a logged trajectory parameterised by arc length.

    Arc length ``s`` is the cumulative xy distance between logged poses, so it
    is non-decreasing and constant over stationary stretches. The reference
    ``s_ref(t)`` interpolates the logged ``(t_i, s_i)`` pairs linearly and
    continues past the log end at the slope of the last segment: a disturbed
    agent then drives on to the track end at that speed instead of braking for
    a standing end-of-log target (poses are clamped to the track and the
    predictor ends its output at the track end).
    """

    def __init__(self, trajectory: Trajectory) -> None:
        if trajectory.is_empty():
            raise ValueError("a track needs at least one logged pose")
        self._t0_us = int(trajectory.timestamps_us[0])
        self._t = (trajectory.timestamps_us.astype(np.int64) - self._t0_us) / 1e6
        xyz = trajectory.positions.astype(np.float64)
        yaw = np.unwrap(trajectory.yaws.astype(np.float64))
        self._s = np.concatenate(
            ([0.0], np.cumsum(np.hypot(np.diff(xyz[:, 0]), np.diff(xyz[:, 1]))))
        )
        self._segment_speed = np.maximum(np.diff(self._s) / np.diff(self._t), 0.0)
        # Geometry lookups need strictly increasing arc length; a stationary
        # stretch collapses to its first pose.
        self._geom_s, first_idx = np.unique(self._s, return_index=True)
        self._geom_xyz = xyz[first_idx]
        self._geom_yaw = yaw[first_idx]

    @property
    def length(self) -> float:
        """Arc length of the whole track [m]."""
        return float(self._s[-1])

    def _tau(self, t_us) -> np.ndarray:
        return (np.asarray(t_us, dtype=np.int64) - self._t0_us) / 1e6

    def s_ref(self, t_us):
        """Reference arc length at ``t_us`` (scalar or array of microsecond timestamps)."""
        tau = self._tau(t_us)
        s = np.interp(tau, self._t, self._s)
        if self._segment_speed.size:
            s = np.where(
                tau > self._t[-1],
                self._s[-1] + self._segment_speed[-1] * (tau - self._t[-1]),
                s,
            )
        return float(s) if np.ndim(s) == 0 else s

    def v_ref(self, t_us):
        """Reference speed at ``t_us``: the slope of the segment containing it, never negative."""
        tau = self._tau(t_us)
        if not self._segment_speed.size:
            return 0.0 if np.ndim(tau) == 0 else np.zeros(np.shape(tau))
        segment = np.searchsorted(self._t, tau, side="right") - 1
        v = np.where(
            segment < 0,
            0.0,
            self._segment_speed[np.clip(segment, 0, self._segment_speed.size - 1)],
        )
        return float(v) if np.ndim(v) == 0 else v

    def pose_at_s(self, s) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate ``(x, y, z, yaw)`` along the track at arc length ``s`` (clamped to the track)."""
        s = np.clip(np.asarray(s, dtype=np.float64), 0.0, self.length)
        x = np.interp(s, self._geom_s, self._geom_xyz[:, 0])
        y = np.interp(s, self._geom_s, self._geom_xyz[:, 1])
        z = np.interp(s, self._geom_s, self._geom_xyz[:, 2])
        yaw = np.interp(s, self._geom_s, self._geom_yaw)
        return x, y, z, np.arctan2(np.sin(yaw), np.cos(yaw))
