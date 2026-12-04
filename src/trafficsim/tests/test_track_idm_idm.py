# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The intelligent-driver-model law and its forward roll against a virtual leader."""

from __future__ import annotations

import math

import numpy as np
import pytest
from alpasim_trafficsim.track_idm.config import IdmConfig
from alpasim_trafficsim.track_idm.idm import MIN_GAP_M, idm_acceleration, idm_plan

DT_US = 100_000


def test_free_road_term_alone_follows_the_textbook_law() -> None:
    cfg = IdmConfig()
    for v in (0.0, 5.0, 10.0):
        assert idm_acceleration(v, v, 1e9, 10.0, cfg) == pytest.approx(
            cfg.a * (1.0 - (v / 10.0) ** cfg.delta)
        )


def test_equilibrium_gap_balances_the_free_road_term() -> None:
    cfg = IdmConfig()
    v = 8.0
    s_star = cfg.s0 + v * cfg.T
    assert idm_acceleration(v, v, s_star, 10.0, cfg) == pytest.approx(
        cfg.a * (1.0 - (v / 10.0) ** cfg.delta - 1.0)
    )


def test_closing_speed_widens_the_desired_gap_and_clips_at_b_max() -> None:
    cfg = IdmConfig()
    v, v_leader, gap = 10.0, 0.0, 15.0
    s_star = cfg.s0 + v * cfg.T + v * (v - v_leader) / (2.0 * math.sqrt(cfg.a * cfg.b))
    assert cfg.a * (1.0 - 1.0 - (s_star / gap) ** 2) < -cfg.b_max
    assert idm_acceleration(v, v_leader, gap, 10.0, cfg) == -cfg.b_max
    # Without the closing-speed term the same gap would only brake moderately.
    assert idm_acceleration(v, v, gap, 10.0, cfg) > -cfg.b


def test_being_above_a_standing_desired_speed_brakes_at_most_a() -> None:
    cfg = IdmConfig()
    assert idm_acceleration(5.0, 0.0, 1e9, 0.1, cfg) == pytest.approx(-cfg.a)
    assert idm_acceleration(2.0, 0.0, 10.0, 0.1, cfg) == pytest.approx(
        -cfg.a
        * (1.0 + (cfg.s0 + 2.0 * cfg.T + 2.0 * 2.0 / math.sqrt(12.0)) ** 2 / 100.0)
    )


def test_plan_recomputes_the_gap_per_sample_and_never_reverses() -> None:
    cfg = IdmConfig()
    s_conflict = 12.0
    s, v, a_first = idm_plan(
        s=0.0,
        v=10.0,
        s_conflict=s_conflict,
        leader_speed=0.0,
        v_desired=10.0,
        dt_us=DT_US,
        num_samples=30,
        cfg=cfg,
    )

    assert a_first == pytest.approx((v[0] - 10.0) / 0.1)
    assert a_first == pytest.approx(-cfg.b_max)
    assert np.all(np.diff(s) >= 0.0)
    assert np.all(v >= 0.0)
    assert s[-1] < s_conflict
    # The last step is evaluated at the remaining free arc length, not the initial gap.
    expected_last_a = idm_acceleration(
        float(v[-2]), 0.0, max(s_conflict - float(s[-2]), MIN_GAP_M), 10.0, cfg
    )
    assert v[-1] == pytest.approx(max(v[-2] + expected_last_a * 0.1, 0.0))


def test_plan_inside_the_minimum_gap_brakes_at_b_max() -> None:
    cfg = IdmConfig()
    _, v, a_first = idm_plan(
        s=5.0,
        v=3.0,
        s_conflict=5.0 + MIN_GAP_M,
        leader_speed=3.0,
        v_desired=10.0,
        dt_us=DT_US,
        num_samples=3,
        cfg=cfg,
    )
    assert a_first == pytest.approx(-cfg.b_max)
    np.testing.assert_allclose(v, [2.4, 1.8, 1.2])
