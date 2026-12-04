# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Typed configuration of the track-based IDM traffic model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class IdmConfig:
    """Intelligent-driver-model constants."""

    a: float = 1.5
    """Maximum acceleration [m/s^2]; also the upper clip of the IDM output."""
    b: float = 2.0
    """Comfortable deceleration [m/s^2] entering the desired-gap term."""
    b_max: float = 6.0
    """Deceleration limit [m/s^2] applied to the IDM output."""
    T: float = 1.5
    """Desired time headway [s]."""
    s0: float = 2.0
    """Minimum standstill gap [m]."""
    delta: float = 4.0
    """Free-road acceleration exponent."""


@dataclass
class ConvergenceConfig:
    """Quintic re-convergence onto the logged reference after a disturbance.

    Leaving the reference anchors an end time ``t_end`` at which the agent is
    back on it; the quintic is re-fitted every step over the remaining time.
    The approach time grows with the arc-length offset (see
    ``profile.approach_time_s``) between the two horizon bounds.
    """

    horizon_min_s: float = 2.0
    """Shortest approach anchored when an agent leaves the reference [s]."""
    horizon_max_s: float = 6.0
    """Longest approach anchored when an agent leaves the reference [s]."""
    a_max: float = 2.0
    """Acceleration limit while converging [m/s^2]."""
    brake_comfort: float = 3.0
    """Deceleration limit of the quintic tracking law [m/s^2]."""
    speed_margin_mps: float = 2.0
    """Allowed speed above the reference speed while catching up [m/s]."""
    eps_s: float = 0.05
    """Arc-length tolerance for counting an agent as on the reference [m]."""
    eps_v: float = 0.1
    """Speed tolerance for counting an agent as on the reference [m/s]."""


def _default_idm_classes() -> list[str]:
    return ["car", "truck", "cyclist"]


@dataclass
class TrackIdmConfig:
    """Track-based IDM traffic model."""

    time_step_us: int = 100_000
    """Service step [us]: one request advances the model by one step, so it equals the runtime control timestep."""
    horizon_s: float = 1.5
    """Planned-trajectory horizon checked for conflicts [s]."""
    cushion_m: float = 0.2
    """Inflation of the checking agent's box on every side [m]."""
    bearing_deg: float = 120.0
    """Half-angle of the heading cone in which partners count as ahead [deg]."""
    headway_s: float = 1.0
    """Time headway of agents off their reference [s]: their plan may not reach where a partner was this long before."""
    idm: IdmConfig = field(default_factory=IdmConfig)
    convergence: ConvergenceConfig = field(default_factory=ConvergenceConfig)
    idm_classes: list[str] = field(default_factory=_default_idm_classes)
    """Obstacle classes (``catk.obstacle_classes``) that yield; the rest stay on replay."""
