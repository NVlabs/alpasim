# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Planned trajectories and the search for the first box conflict along them."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PlannedTrajectory:
    """One object's planned samples at the shared horizon times ``t_now + k dt``."""

    object_id: str
    xy: np.ndarray
    """(K, 2) box-centre positions."""
    yaw: np.ndarray
    """(K,) headings [rad]."""
    velocity: np.ndarray
    """(K, 2) xy velocities [m/s]."""
    valid: np.ndarray
    """(K,) bool; False where the object has no pose at that sample."""
    size: tuple[float, float]
    """Box (length along heading, width) [m]."""


def bearing_within(
    x: float, y: float, yaw: float, px: float, py: float, half_angle_rad: float
) -> bool:
    """Whether the point ``(px, py)`` lies within ``half_angle_rad`` of the heading ``yaw`` seen from ``(x, y)``."""
    bearing = math.atan2(py - y, px - x) - yaw
    return abs(math.atan2(math.sin(bearing), math.cos(bearing))) <= half_angle_rad


def oriented_boxes_overlap(
    centers_a: np.ndarray,
    yaws_a: np.ndarray,
    size_a,
    centers_b: np.ndarray,
    yaws_b: np.ndarray,
    size_b,
) -> np.ndarray:
    """Separating-axis overlap test of two oriented boxes per row of the inputs.

    Sizes are ``(length, width)`` pairs, one for all rows or one per row.
    """
    half_size_a = 0.5 * np.broadcast_to(
        np.asarray(size_a, dtype=float), (len(yaws_a), 2)
    )
    half_size_b = 0.5 * np.broadcast_to(
        np.asarray(size_b, dtype=float), (len(yaws_b), 2)
    )
    heading_a = np.stack([np.cos(yaws_a), np.sin(yaws_a)], axis=-1)
    heading_b = np.stack([np.cos(yaws_b), np.sin(yaws_b)], axis=-1)
    normal_a = np.stack([-heading_a[:, 1], heading_a[:, 0]], axis=-1)
    normal_b = np.stack([-heading_b[:, 1], heading_b[:, 0]], axis=-1)
    axes = np.stack([heading_a, normal_a, heading_b, normal_b], axis=1)
    offset = (centers_b - centers_a)[:, None, :]
    half_a = (
        np.abs(np.sum(axes * heading_a[:, None, :], axis=-1)) * half_size_a[:, None, 0]
        + np.abs(np.sum(axes * normal_a[:, None, :], axis=-1)) * half_size_a[:, None, 1]
    )
    half_b = (
        np.abs(np.sum(axes * heading_b[:, None, :], axis=-1)) * half_size_b[:, None, 0]
        + np.abs(np.sum(axes * normal_b[:, None, :], axis=-1)) * half_size_b[:, None, 1]
    )
    separated = np.abs(np.sum(axes * offset, axis=-1)) > half_a + half_b
    return ~separated.any(axis=1)


def inflated(size: tuple[float, float], cushion_m: float) -> tuple[float, float]:
    """The box grown by ``cushion_m`` on every side."""
    return size[0] + 2.0 * cushion_m, size[1] + 2.0 * cushion_m


@dataclass(frozen=True)
class Conflict:
    sample: int
    """0-based index of the plan sample whose cushioned box overlaps the partner."""
    partner_sample: int
    """Index of the partner sample it overlaps: ``sample`` less the headway shift."""
    partner: PlannedTrajectory


def first_conflict(
    plan: PlannedTrajectory,
    partners: list[PlannedTrajectory],
    *,
    cushion_m: float,
    headway_steps: int = 0,
) -> Conflict | None:
    """The earliest sample at which ``plan``'s cushioned box overlaps a partner's box.

    The partner is taken ``headway_steps`` samples earlier (clamped to its
    first sample), so with a headway the plan may not reach where the partner
    was that long before. Several partners conflicting at the same first
    sample resolve to the one whose centre is nearest.
    """
    if not partners:
        return None
    num_samples = len(plan.valid)
    partner_idx = np.maximum(np.arange(num_samples) - headway_steps, 0)
    partner_xy = np.stack([partner.xy[partner_idx] for partner in partners])
    partner_yaw = np.stack([partner.yaw[partner_idx] for partner in partners])
    partner_valid = np.stack([partner.valid[partner_idx] for partner in partners])
    partner_size = np.repeat(
        np.array([partner.size for partner in partners]), num_samples, axis=0
    )
    overlap = oriented_boxes_overlap(
        np.tile(plan.xy, (len(partners), 1)),
        np.tile(plan.yaw, len(partners)),
        inflated(plan.size, cushion_m),
        partner_xy.reshape(-1, 2),
        partner_yaw.reshape(-1),
        partner_size,
    ).reshape(len(partners), num_samples)
    overlap &= plan.valid[None, :] & partner_valid
    if not overlap.any():
        return None
    first_sample = np.where(overlap.any(axis=1), overlap.argmax(axis=1), num_samples)
    sample = int(first_sample.min())
    tied = np.flatnonzero(first_sample == sample)
    offsets = partner_xy[tied, sample] - plan.xy[sample]
    nearest = tied[int(np.argmin(np.hypot(offsets[:, 0], offsets[:, 1])))]
    return Conflict(sample, int(partner_idx[sample]), partners[nearest])
