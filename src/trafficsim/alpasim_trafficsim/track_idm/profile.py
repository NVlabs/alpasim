# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Desired speed profile of one agent along its track.

An agent on its reference replays the log. Leaving it anchors an end time
``t_end`` at which the agent is back on the reference; until then every step
re-fits a quintic ``s(tau)`` from the current state to the reference at
``t_end`` over the remaining time and tracks it with bounded acceleration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ConvergenceConfig
from .track import Track

APPROACH_TIME_PER_OFFSET_S = 2.0
"""Approach time per second of reference travel the agent is away [s/s]."""
APPROACH_TIME_BASE_S = 1.0
"""Approach time added regardless of the offset [s]."""
APPROACH_SPEED_FLOOR_MPS = 1.0
"""Reference speed the offset is measured against when the log is slower."""


@dataclass
class AgentState:
    """Arc length, speed and last applied acceleration of an agent on its track."""

    s: float
    v: float
    a: float
    t_end_us: int | None = None
    """End of the anchored approach to the reference; None on the reference and after an IDM step."""


def on_reference(
    state: AgentState, track: Track, t_now_us: int, cfg: ConvergenceConfig
) -> bool:
    return (
        abs(state.s - track.s_ref(t_now_us)) <= cfg.eps_s
        and abs(state.v - track.v_ref(t_now_us)) <= cfg.eps_v
    )


def approach_time_s(offset_m: float, v_ref: float, cfg: ConvergenceConfig) -> float:
    """Time anchored to close an arc-length offset to a reference moving at ``v_ref``."""
    travel_s = abs(offset_m) / max(v_ref, APPROACH_SPEED_FLOOR_MPS)
    return float(
        np.clip(
            APPROACH_TIME_PER_OFFSET_S * travel_s + APPROACH_TIME_BASE_S,
            cfg.horizon_min_s,
            cfg.horizon_max_s,
        )
    )


def quintic_speeds(
    state: AgentState,
    *,
    s_end: float,
    v_end: float,
    horizon_s: float,
    taus: np.ndarray,
) -> np.ndarray:
    """Speed of the quintic from ``state`` to ``(s_end, v_end, a=0)`` at ``horizon_s``, sampled at ``taus``."""
    T = horizon_s
    coefficient_rows = np.array(
        [
            [T**3, T**4, T**5],
            [3 * T**2, 4 * T**3, 5 * T**4],
            [6 * T, 12 * T**2, 20 * T**3],
        ]
    )
    residuals = np.array(
        [
            s_end - (state.s + state.v * T + 0.5 * state.a * T**2),
            v_end - (state.v + state.a * T),
            -state.a,
        ]
    )
    c3, c4, c5 = np.linalg.solve(coefficient_rows, residuals)
    return (
        state.v
        + state.a * taus
        + 3 * c3 * taus**2
        + 4 * c4 * taus**3
        + 5 * c5 * taus**4
    )


def converge_plan(
    state: AgentState,
    track: Track,
    *,
    t_now_us: int,
    dt_us: int,
    num_samples: int,
    cfg: ConvergenceConfig,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Roll the quintic tracking law over ``num_samples`` steps of ``dt_us``.

    A state without an end time, or whose end time has passed, anchors a new
    one ``approach_time_s`` ahead (rounded to whole steps). The quintic runs
    from the state to the reference at that end time; samples past it ride the
    reference speed. Each step commands ``(s'(k dt) - v) / dt`` clipped to
    ``[-brake_comfort, a_max]``; the speed never drops below zero and never
    exceeds the reference speed by more than ``speed_margin_mps``. Returns the
    sampled arc lengths and speeds, the acceleration applied over the first
    step and the end time.
    """
    dt = dt_us / 1e6
    t_end_us = state.t_end_us
    if t_end_us is None or t_end_us <= t_now_us:
        approach_s = approach_time_s(
            state.s - track.s_ref(t_now_us), track.v_ref(t_now_us), cfg
        )
        t_end_us = t_now_us + dt_us * max(1, round(approach_s * 1e6 / dt_us))
    remaining_s = (t_end_us - t_now_us) / 1e6

    taus = dt * np.arange(1, num_samples + 1)
    sample_ts_us = t_now_us + dt_us * np.arange(1, num_samples + 1)
    planned_v = quintic_speeds(
        state,
        s_end=track.s_ref(t_end_us),
        v_end=track.v_ref(t_end_us),
        horizon_s=remaining_s,
        taus=taus,
    )
    reference_v = track.v_ref(sample_ts_us)
    past_end = sample_ts_us > t_end_us
    planned_v = np.where(past_end, reference_v, planned_v)
    speed_caps = reference_v + cfg.speed_margin_mps

    s_samples = np.empty(num_samples)
    v_samples = np.empty(num_samples)
    s, v = state.s, state.v
    for k in range(num_samples):
        a = np.clip((planned_v[k] - v) / dt, -cfg.brake_comfort, cfg.a_max)
        v_next = min(max(v + a * dt, 0.0), speed_caps[k])
        s += 0.5 * (v + v_next) * dt
        v = v_next
        s_samples[k] = s
        v_samples[k] = v
    return s_samples, v_samples, (v_samples[0] - state.v) / dt, int(t_end_us)
