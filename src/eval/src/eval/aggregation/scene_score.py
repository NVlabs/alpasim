# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import math
from dataclasses import dataclass

from eval.schema import SceneScoreConfig

REQUIRED_SCENE_SCORE_METRICS = (
    "progress_clipped_rel",
    "gt_dist_traveled_m",
    "collision_at_fault",
    "offroad",
    "left_corridor_laterally",
)


@dataclass(frozen=True)
class SceneScoreResult:
    score: float
    progress_score: float
    failure_reason: str | None


def _required_finite_float(row: dict[str, object], key: str) -> float:
    if key not in row:
        raise ValueError(f"Cannot compute scene score: missing metric '{key}'.")
    value = row[key]
    if not isinstance(value, (int, float)):
        raise ValueError(
            f"Cannot compute scene score: metric '{key}' has non-numeric value "
            f"{value!r}."
        )
    value_float = float(value)
    if math.isnan(value_float) or math.isinf(value_float):
        raise ValueError(
            f"Cannot compute scene score: metric '{key}' has non-finite value "
            f"{value!r}."
        )
    return value_float


def _required_scene_score_values(row: dict[str, object]) -> dict[str, float]:
    return {
        key: _required_finite_float(row, key) for key in REQUIRED_SCENE_SCORE_METRICS
    }


def _progress_score(
    values: dict[str, float],
    scene_score_config: SceneScoreConfig,
) -> float:
    if (
        values["gt_dist_traveled_m"]
        < scene_score_config.min_gt_distance_for_full_score_m
    ):
        return 1.0

    progress_clipped_rel = min(max(values["progress_clipped_rel"], 0.0), 1.0)
    return min(
        progress_clipped_rel / scene_score_config.progress_saturation_threshold,
        1.0,
    )


def _failure_reason(
    values: dict[str, float],
    stop_penalty: float,
    light_penalty: float,
) -> str | None:
    if values["collision_at_fault"] != 0.0:
        return "collision_at_fault"
    if values["offroad"] != 0.0:
        return "offroad"
    # Leaving the corridor sideways is a failure; leaving it by driving past the
    # end of the recording is not, and is handled by timestep truncation alone.
    if values["left_corridor_laterally"] != 0.0:
        return "left_corridor_laterally"
    if values.get("scenario_rules_entry_prohibition_violation", 0.0) > 0:
        return "entry_prohibition"
    if values.get("scenario_rules_keep_out_overlap_m2", 0.0) > 0:
        return "keep_out"
    if stop_penalty == 1:
        return "did_not_stop"
    if light_penalty == 1:
        return "ran_red_light"
    return None


def validate_scene_score_config(scene_score_config: SceneScoreConfig) -> None:
    threshold = scene_score_config.progress_saturation_threshold
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("progress_saturation_threshold must be positive and finite")


def _penalty(row: dict[str, object], metric: str) -> float:
    """The worst confirmed penalty of a rule metric; 0 when the rule was not evaluated."""
    if row.get(metric) is None:
        return 0.0
    penalty = _required_finite_float(row, metric)
    if not 0 <= penalty <= 1:
        raise ValueError(f"{metric} must be between 0 and 1")
    return penalty


def score_rollout(
    row: dict[str, object],
    scene_score_config: SceneScoreConfig,
) -> SceneScoreResult:
    validate_scene_score_config(scene_score_config)
    values = _required_scene_score_values(row)
    for metric in (
        "scenario_rules_entry_prohibition_violation",
        "scenario_rules_keep_out_overlap_m2",
    ):
        if row.get(metric) is not None:
            values[metric] = _required_finite_float(row, metric)
    stop_penalty = _penalty(row, "scenario_rules_stop_sign_penalty")
    light_penalty = _penalty(row, "scenario_rules_traffic_light_penalty")
    progress_score = _progress_score(values, scene_score_config)
    failure_reason = _failure_reason(values, stop_penalty, light_penalty)
    if failure_reason is not None:
        return SceneScoreResult(
            score=0.0,
            progress_score=progress_score,
            failure_reason=failure_reason,
        )
    return SceneScoreResult(
        score=progress_score * (1 - max(stop_penalty, light_penalty)),
        progress_score=progress_score,
        failure_reason=None,
    )
