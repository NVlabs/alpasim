# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Replay-or-converge speed profile of a single agent along its track."""

from __future__ import annotations

import numpy as np
import pytest
from alpasim_trafficsim.track_idm.config import ConvergenceConfig
from alpasim_trafficsim.track_idm.profile import (
    AgentState,
    approach_time_s,
    converge_plan,
    on_reference,
    quintic_speeds,
)
from alpasim_trafficsim.track_idm.track import Track
from alpasim_utils.geometry import Trajectory

DT_US = 100_000
DT_S = 0.1
NUM_SAMPLES = 15


def _constant_speed_track(
    speed: float, *, duration_s: float = 60.0, stop_after_s: float | None = None
) -> Track:
    timestamps_us = DT_US * np.arange(int(duration_s / 0.1) + 1, dtype=np.uint64)
    t = timestamps_us.astype(np.float64) / 1e6
    if stop_after_s is None:
        x = speed * t
    else:
        x = speed * np.minimum(t, stop_after_s)
    positions = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1)
    quaternions = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
    return Track(Trajectory(timestamps_us, positions, quaternions))


def _converge_until_on_reference(
    track: Track,
    state: AgentState,
    t_us: int,
    cfg: ConvergenceConfig,
    *,
    max_steps: int,
) -> tuple[list[float], int, list[int]]:
    """Speeds per step, the number of steps taken and every end time anchored on the way."""
    speeds = [state.v]
    anchors: list[int] = []
    for step in range(max_steps):
        if on_reference(state, track, t_us, cfg):
            return speeds, step, anchors
        s, v, a, t_end_us = converge_plan(
            state, track, t_now_us=t_us, dt_us=DT_US, num_samples=NUM_SAMPLES, cfg=cfg
        )
        if not anchors or anchors[-1] != t_end_us:
            anchors.append(t_end_us)
        assert v[0] >= 0.0
        assert v[0] <= track.v_ref(t_us + DT_US) + cfg.speed_margin_mps + 1e-9
        state = AgentState(float(s[0]), float(v[0]), float(a), t_end_us)
        speeds.append(state.v)
        t_us += DT_US
    pytest.fail(f"not on the reference after {max_steps} steps")


def test_on_reference_applies_both_tolerances() -> None:
    track = _constant_speed_track(10.0)
    cfg = ConvergenceConfig()
    t_us = 2_000_000
    s_ref, v_ref = track.s_ref(t_us), track.v_ref(t_us)

    assert on_reference(AgentState(s_ref, v_ref, 0.0), track, t_us, cfg)
    assert on_reference(AgentState(s_ref - 0.04, v_ref + 0.09, 0.0), track, t_us, cfg)
    assert not on_reference(AgentState(s_ref - 0.06, v_ref, 0.0), track, t_us, cfg)
    assert not on_reference(AgentState(s_ref, v_ref - 0.11, 0.0), track, t_us, cfg)


def test_approach_time_grows_with_the_offset_between_the_horizon_bounds() -> None:
    cfg = ConvergenceConfig()
    assert approach_time_s(0.5, 10.0, cfg) == cfg.horizon_min_s
    assert approach_time_s(10.0, 10.0, cfg) == pytest.approx(3.0)
    assert approach_time_s(-10.0, 10.0, cfg) == pytest.approx(3.0)
    assert approach_time_s(100.0, 10.0, cfg) == cfg.horizon_max_s
    # A standing reference measures the offset against 1 m/s.
    assert approach_time_s(1.0, 0.0, cfg) == pytest.approx(3.0)


def test_quintic_meets_the_end_state_and_integrates_to_the_end_position() -> None:
    state = AgentState(s=3.0, v=8.0, a=-1.0)
    s_end, v_end, horizon_s = 30.0, 11.0, 2.5
    taus = np.linspace(0.0, horizon_s, 2501)

    v = quintic_speeds(state, s_end=s_end, v_end=v_end, horizon_s=horizon_s, taus=taus)

    assert v[0] == pytest.approx(state.v)
    assert v[-1] == pytest.approx(v_end)
    assert (v[1] - v[0]) / (taus[1] - taus[0]) == pytest.approx(state.a, abs=1e-2)
    assert (v[-1] - v[-2]) / (taus[1] - taus[0]) == pytest.approx(0.0, abs=1e-2)
    assert state.s + np.trapezoid(v, taus) == pytest.approx(s_end, abs=1e-6)


@pytest.mark.parametrize("offset_m", [0.5, 2.0, 5.0])
def test_converges_from_behind_by_the_anchored_end_time(offset_m: float) -> None:
    track = _constant_speed_track(10.0)
    cfg = ConvergenceConfig()
    t_us = 1_000_000
    state = AgentState(track.s_ref(t_us) - offset_m, track.v_ref(t_us), 0.0)

    speeds, steps, anchors = _converge_until_on_reference(
        track, state, t_us, cfg, max_steps=100
    )

    assert steps > 0
    assert anchors[0] == t_us + round(approach_time_s(offset_m, 10.0, cfg) * 1e6)
    assert t_us + steps * DT_US <= anchors[-1] + 2 * DT_US
    assert all(later > earlier for earlier, later in zip(anchors, anchors[1:]))
    speed_changes = np.diff(speeds)
    assert np.max(speed_changes) <= cfg.a_max * DT_S + 1e-6
    assert np.min(speed_changes) >= -cfg.brake_comfort * DT_S - 1e-6
    assert min(speeds) >= 0.0
    assert max(speeds) <= 10.0 + cfg.speed_margin_mps + 1e-9


def test_the_plan_lands_on_the_reference_at_the_end_time() -> None:
    track = _constant_speed_track(10.0)
    cfg = ConvergenceConfig()
    t_us = 1_000_000
    state = AgentState(track.s_ref(t_us) - 0.5, 10.0, 0.0, t_end_us=t_us + 2_000_000)

    s, v, _, t_end_us = converge_plan(
        state, track, t_now_us=t_us, dt_us=DT_US, num_samples=25, cfg=cfg
    )

    assert t_end_us == state.t_end_us
    # The quintic is feasible under the caps, so the trapezoid roll lands on it.
    assert s[19] == pytest.approx(track.s_ref(t_end_us), abs=1e-3)
    assert v[19] == pytest.approx(track.v_ref(t_end_us), abs=1e-9)
    assert max(v) > 10.0
    # Past the end time the plan rides the reference.
    np.testing.assert_allclose(v[20:], 10.0, atol=1e-9)


def test_an_expired_end_time_is_re_anchored_from_the_current_offset() -> None:
    track = _constant_speed_track(10.0)
    cfg = ConvergenceConfig()
    t_us = 3_000_000
    state = AgentState(track.s_ref(t_us) - 10.0, 10.0, 0.0, t_end_us=t_us)

    _, _, _, t_end_us = converge_plan(
        state, track, t_now_us=t_us, dt_us=DT_US, num_samples=NUM_SAMPLES, cfg=cfg
    )

    assert t_end_us == t_us + round(approach_time_s(10.0, 10.0, cfg) * 1e6)


def test_catching_up_from_far_behind_is_capped_at_reference_plus_margin() -> None:
    track = _constant_speed_track(10.0)
    cfg = ConvergenceConfig()
    t_us = 1_000_000
    state = AgentState(track.s_ref(t_us) - 30.0, 0.0, 0.0)

    speeds, _, _ = _converge_until_on_reference(track, state, t_us, cfg, max_steps=600)

    assert max(speeds) == pytest.approx(10.0 + cfg.speed_margin_mps)
    assert np.max(np.diff(speeds)) <= cfg.a_max * DT_S + 1e-6
    assert np.min(np.diff(speeds)) >= -cfg.brake_comfort * DT_S - 1e-6


def test_speed_cap_follows_the_reference_even_when_the_log_stops_abruptly() -> None:
    track = _constant_speed_track(10.0, stop_after_s=1.0)
    cfg = ConvergenceConfig()
    t_us = 950_000
    state = AgentState(track.s_ref(t_us) - 20.0, 10.0 + cfg.speed_margin_mps, 0.0)

    _, v, a = converge_plan(
        state, track, t_now_us=t_us, dt_us=DT_US, num_samples=NUM_SAMPLES, cfg=cfg
    )[:3]

    assert track.v_ref(t_us + DT_US) + cfg.speed_margin_mps == pytest.approx(2.0)
    assert v[0] == pytest.approx(2.0)
    assert a == pytest.approx((2.0 - state.v) / DT_S)
    assert np.all(v <= 2.0 + 1e-9)
