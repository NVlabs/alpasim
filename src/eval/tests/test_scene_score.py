# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import math

import pytest

from eval.aggregation.scene_score import score_rollout
from eval.schema import SceneScoreConfig


def _score_row(**overrides: object) -> dict[str, object]:
    row = {
        "progress_clipped_rel": 0.4,
        "progress_rel": 0.4,
        "gt_dist_traveled_m": 10.0,
        "collision_at_fault": 0.0,
        "offroad": 0.0,
        "dist_to_gt_trajectory": 0.0,
        "left_corridor_laterally": 0.0,
    }
    row.update(overrides)
    return row


def test_score_rollout_continuous_progress_score() -> None:
    result = score_rollout(_score_row(progress_clipped_rel=0.4), SceneScoreConfig())

    assert result.score == pytest.approx(0.5)
    assert result.progress_score == pytest.approx(0.5)
    assert result.failure_reason is None


def test_score_rollout_short_gt_distance_gets_full_progress_score() -> None:
    result = score_rollout(
        _score_row(progress_clipped_rel=0.0, gt_dist_traveled_m=4.9),
        SceneScoreConfig(),
    )

    assert result.score == 1.0
    assert result.progress_score == 1.0
    assert result.failure_reason is None


def test_score_rollout_deviation_does_not_hard_fail() -> None:
    result = score_rollout(
        _score_row(progress_clipped_rel=0.8, dist_to_gt_trajectory=11.0),
        SceneScoreConfig(),
    )

    assert result.score == 1.0
    assert result.progress_score == 1.0
    assert result.failure_reason is None


@pytest.mark.parametrize(
    "failure_metric",
    ["collision_at_fault", "offroad", "left_corridor_laterally"],
)
def test_score_rollout_collision_or_offroad_hard_fails(failure_metric: str) -> None:
    result = score_rollout(
        _score_row(progress_clipped_rel=0.8, **{failure_metric: 1.0}),
        SceneScoreConfig(),
    )

    assert result.score == 0.0
    assert result.progress_score == 1.0
    assert result.failure_reason == failure_metric


def test_score_rollout_requires_finite_metrics() -> None:
    row = _score_row(progress_clipped_rel=math.nan)

    with pytest.raises(
        ValueError,
        match="metric 'progress_clipped_rel' has non-finite value",
    ):
        score_rollout(row, SceneScoreConfig())


def test_score_rollout_lateral_corridor_exit_hard_fails() -> None:
    result = score_rollout(_score_row(left_corridor_laterally=1.0), SceneScoreConfig())

    assert result.score == 0.0
    assert result.failure_reason == "left_corridor_laterally"


def test_score_rollout_forward_corridor_exit_does_not_fail() -> None:
    # Far from the recording, but only because the ego drove past its end.
    result = score_rollout(
        _score_row(
            progress_clipped_rel=1.0,
            dist_to_gt_trajectory=20.0,
            left_corridor_laterally=0.0,
        ),
        SceneScoreConfig(),
    )

    assert result.failure_reason is None
    assert result.score == 1.0


@pytest.mark.parametrize("confirmed, expected", [(1.0, 0.0), (0.0, 1.0), (None, 1.0)])
def test_only_confirmed_entry_affects_nudge_score(confirmed, expected):
    row = _score_row(
        progress_clipped_rel=1.0,
        wrong_lane=1.0,
        scenario_rules_entry_prohibition_violation=confirmed,
    )
    result = score_rollout(row, SceneScoreConfig())
    assert result.score == expected
    assert result.failure_reason == ("entry_prohibition" if confirmed else None)


@pytest.mark.parametrize(
    "overlap, failed", [(None, False), (0.0, False), (1e-8, True), (7.2, True)]
)
def test_positive_keep_out_area_fails_rollout(overlap, failed):
    row = _score_row(scenario_rules_keep_out_overlap_m2=overlap)
    result = score_rollout(row, SceneScoreConfig())
    assert result.failure_reason == ("keep_out" if failed else None)
    assert result.score == (0 if failed else result.progress_score)


@pytest.mark.parametrize(
    ("penalty", "expected", "reason"),
    [
        (None, 0.5, None),
        (0, 0.5, None),
        (0.10, 0.45, None),
        (0.15, 0.425, None),
        (1, 0, "did_not_stop"),
    ],
)
def test_stop_penalty_scales_progress_score(penalty, expected, reason):
    result = score_rollout(
        _score_row(scenario_rules_stop_sign_penalty=penalty), SceneScoreConfig()
    )
    assert result.progress_score == 0.5
    assert result.score == pytest.approx(expected)
    assert result.failure_reason == reason


@pytest.mark.parametrize(
    ("stop_penalty", "light_penalty", "expected", "reason"),
    [
        (0.10, 0.15, 0.425, None),
        (0.15, 0.10, 0.425, None),
        (0, 0.15, 0.425, None),
        (0, 1, 0, "ran_red_light"),
        (1, 0.15, 0, "did_not_stop"),
    ],
)
def test_worst_stop_or_red_light_penalty_scales_progress_score(
    stop_penalty, light_penalty, expected, reason
):
    result = score_rollout(
        _score_row(
            scenario_rules_stop_sign_penalty=stop_penalty,
            scenario_rules_traffic_light_penalty=light_penalty,
        ),
        SceneScoreConfig(),
    )
    assert result.score == pytest.approx(expected)
    assert result.failure_reason == reason


@pytest.mark.parametrize("threshold", [0.0, -0.5, math.nan, math.inf, -math.inf])
def test_score_rollout_rejects_invalid_progress_saturation_threshold(
    threshold: float,
) -> None:
    config = SceneScoreConfig(progress_saturation_threshold=threshold)

    with pytest.raises(
        ValueError, match="progress_saturation_threshold must be positive"
    ):
        score_rollout(_score_row(), config)
