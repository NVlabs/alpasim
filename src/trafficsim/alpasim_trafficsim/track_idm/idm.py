# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The intelligent-driver-model law against a virtual leader on the agent's track."""

from __future__ import annotations

import math

import numpy as np

from .config import IdmConfig

MIN_GAP_M = 0.1
"""Smallest gap the IDM is evaluated with; shorter free arc lengths count as this."""


def idm_acceleration(
    v: float, v_leader: float, gap: float, v_desired: float, cfg: IdmConfig
) -> float:
    """IDM acceleration clipped to ``[-b_max, a]``.

    The free-road term is floored at -1 so that being above the desired speed
    alone never brakes harder than ``a``; hard braking comes from the
    interaction term only.
    """
    delta_v = v - v_leader
    s_star = cfg.s0 + max(
        0.0, v * cfg.T + v * delta_v / (2.0 * math.sqrt(cfg.a * cfg.b))
    )
    free_road = max(1.0 - (v / v_desired) ** cfg.delta, -1.0)
    a = cfg.a * (free_road - (s_star / gap) ** 2)
    return float(np.clip(a, -cfg.b_max, cfg.a))


def idm_plan(
    *,
    s: float,
    v: float,
    s_conflict: float,
    leader_speed: float,
    v_desired: float,
    dt_us: int,
    num_samples: int,
    cfg: IdmConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Roll the IDM forward over ``num_samples`` steps towards ``s_conflict``.

    The gap of every step is the remaining free arc length to ``s_conflict``
    (at least ``MIN_GAP_M``) and ``leader_speed`` is the leader's speed along
    the agent's heading at the conflict sample. Returns the sampled arc
    lengths and speeds and the acceleration applied over the first step.
    """
    dt = dt_us / 1e6
    s_samples = np.empty(num_samples)
    v_samples = np.empty(num_samples)
    s_k, v_k = s, v
    for k in range(num_samples):
        gap = max(s_conflict - s_k, MIN_GAP_M)
        a = idm_acceleration(v_k, leader_speed, gap, v_desired, cfg)
        v_next = max(v_k + a * dt, 0.0)
        s_k += 0.5 * (v_k + v_next) * dt
        v_k = v_next
        s_samples[k] = s_k
        v_samples[k] = v_k
    return s_samples, v_samples, (v_samples[0] - v) / dt
