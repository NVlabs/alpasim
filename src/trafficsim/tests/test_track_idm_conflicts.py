# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Bearing filter, oriented-box overlap and the first-conflict search."""

from __future__ import annotations

import math

import numpy as np
from alpasim_trafficsim.track_idm.conflicts import (
    PlannedTrajectory,
    bearing_within,
    first_conflict,
    oriented_boxes_overlap,
)

HALF_CONE = math.radians(120.0)
SIZE = (4.5, 2.0)


def test_bearing_cone_excludes_partners_behind_and_keeps_partners_abeam() -> None:
    assert not bearing_within(0.0, 0.0, 0.0, -10.0, 0.0, HALF_CONE)
    assert bearing_within(0.0, 0.0, 0.0, 0.0, 10.0, HALF_CONE)
    assert bearing_within(0.0, 0.0, 0.0, 0.0, -10.0, HALF_CONE)
    assert bearing_within(0.0, 0.0, 0.0, -4.9, 10.0, HALF_CONE)
    assert not bearing_within(0.0, 0.0, 0.0, -6.0, 10.0, HALF_CONE)
    # The cone turns with the heading: facing +y, a partner at -y is behind.
    assert not bearing_within(0.0, 0.0, math.pi / 2, 0.0, -10.0, HALF_CONE)
    assert bearing_within(0.0, 0.0, math.pi / 2, -10.0, 0.0, HALF_CONE)


def test_oriented_box_overlap_per_row() -> None:
    centers_a = np.zeros((4, 2))
    yaws_a = np.zeros(4)
    centers_b = np.array(
        [
            [3.9, 0.0],  # nose to tail, 10 cm into the other box
            [4.1, 0.0],  # nose to tail, 10 cm apart
            [0.0, 2.95],  # crossing box whose length reaches 5 cm into ours
            [
                3.5,
                2.5,
            ],  # diagonal box whose axis-aligned bounds overlap ours but whose body does not
        ]
    )
    yaws_b = np.array([0.0, 0.0, math.pi / 2, math.pi / 4])

    overlap = oriented_boxes_overlap(
        centers_a, yaws_a, (4.0, 2.0), centers_b, yaws_b, (4.0, 2.0)
    )
    np.testing.assert_array_equal(overlap, [True, False, True, False])
    np.testing.assert_array_equal(
        oriented_boxes_overlap(
            centers_a[3:], yaws_a[3:], (4.0, 2.0), centers_b[3:], yaws_b[3:], (4.0, 0.5)
        ),
        [False],
    )


def _plan(
    object_id: str, xs: np.ndarray, *, y: float = 0.0, valid: np.ndarray | None = None
) -> PlannedTrajectory:
    n = len(xs)
    return PlannedTrajectory(
        object_id=object_id,
        xy=np.stack([xs, np.full(n, y)], axis=-1),
        yaw=np.zeros(n),
        velocity=np.zeros((n, 2)),
        valid=np.ones(n, dtype=bool) if valid is None else valid,
        size=SIZE,
    )


def test_first_conflict_picks_the_earliest_sample_then_the_nearest_partner() -> None:
    xs = np.arange(1.0, 16.0)
    plan = _plan("me", xs)
    stopped_at_9_7 = _plan("near", np.full(15, 9.7))
    stopped_at_12 = _plan("far", np.full(15, 12.0))
    never_present = _plan("ghost", np.full(15, 5.0), valid=np.zeros(15, dtype=bool))
    beside = _plan("beside", xs, y=2.5)

    conflict = first_conflict(
        plan, [beside, stopped_at_12, stopped_at_9_7, never_present], cushion_m=0.2
    )
    assert conflict is not None
    assert conflict.sample == 4
    assert conflict.partner_sample == 4
    assert conflict.partner.object_id == "near"

    conflict = first_conflict(plan, [stopped_at_9_7], cushion_m=0.0)
    assert conflict is not None
    assert conflict.sample == 5

    assert first_conflict(plan, [beside, never_present], cushion_m=0.2) is None
    assert first_conflict(plan, [beside], cushion_m=0.6) is not None


def test_headway_shift_compares_against_where_the_partner_was_earlier() -> None:
    # Both drive at 10 m/s; the partner keeps a 6 m bumper gap ahead, so the
    # same-time sweep is clear. Ten samples (1 s) earlier the partner was 10 m
    # further back; its first sample stands in for all of those.
    xs = np.arange(1.0, 16.0)
    plan = _plan("me", xs)
    partner = _plan("ahead", xs + SIZE[0] + 6.0)

    assert first_conflict(plan, [partner], cushion_m=0.2) is None

    conflict = first_conflict(plan, [partner], cushion_m=0.2, headway_steps=10)
    assert conflict is not None
    # Sample 6 is the first whose cushioned nose reaches the partner's first-sample tail.
    assert conflict.sample == 6
    assert conflict.partner_sample == 0

    # A partner that appears only from its sixth sample on is unseen while the
    # shifted index points at its absent samples.
    late = _plan("late", np.full(15, 9.7), valid=np.arange(15) >= 5)
    conflict = first_conflict(plan, [late], cushion_m=0.2)
    assert conflict is not None
    assert (conflict.sample, conflict.partner_sample) == (5, 5)
    conflict = first_conflict(plan, [late], cushion_m=0.2, headway_steps=4)
    assert conflict is not None
    assert (conflict.sample, conflict.partner_sample) == (9, 5)
    assert first_conflict(plan, [late], cushion_m=0.2, headway_steps=10) is None


def test_per_row_box_sizes_match_the_shared_size_test() -> None:
    centers_a = np.zeros((2, 2))
    centers_b = np.array([[4.3, 0.0], [4.3, 0.0]])
    yaws = np.zeros(2)
    shared = oriented_boxes_overlap(
        centers_a, yaws, (4.0, 2.0), centers_b, yaws, (4.0, 2.0)
    )
    per_row = oriented_boxes_overlap(
        centers_a, yaws, (4.0, 2.0), centers_b, yaws, np.array([[4.0, 2.0], [5.0, 2.0]])
    )
    np.testing.assert_array_equal(shared, [False, False])
    np.testing.assert_array_equal(per_row, [False, True])
