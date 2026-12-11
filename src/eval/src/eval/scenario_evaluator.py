# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
Provides a ScenarioEvaluator class that can be called externally by the runtime
to compute metrics for a completed scenario without needing to read from disk.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import polars as pl
from alpasim_utils.types import scene_from_proto

from eval.aggregation.processing import (
    aggregate_and_write_metrics_results_txt,
    gt_corridor_modifiers,
)
from eval.aggregation.scene_score import score_rollout
from eval.data import (
    AggregationType,
    MetricReturn,
    ScenarioEvalInput,
    SimulationResult,
    create_metrics_dataframe,
)
from eval.scenario_rules.reports import write_rollout_report
from eval.schema import EvalConfig
from eval.scorers import STANDARD_SCORERS, create_scorer_group
from eval.scorers.plan_trajectory import PlanTrajectoryScorer
from eval.scorers.scenario_rules import ScenarioRulesScorer

logger = logging.getLogger("alpasim_eval")


@dataclasses.dataclass
class ScenarioEvalResult:
    """
    Result of evaluating a scenario.

    Contains both per-timestep metrics and aggregated metrics.
    """

    # Per-timestep metrics, with two flag series. ``eval_relevant`` is 1.0 from the
    # policy handover on; the aggregation reads it from metrics_df. With
    # ``score_scene`` also ``in_scoring_window``: 1.0 at the timesteps the
    # aggregation keeps. Only the rollout return carries it: it is not in
    # aggregated_metrics or metrics_df.
    timestep_metrics: list[MetricReturn]

    # Aggregated metrics (dict of metric_name -> aggregated_value)
    aggregated_metrics: dict[str, float]

    # Raw polars dataframe with all metric data (for further processing)
    metrics_df: pl.DataFrame | None = None

    # Per-plan series of the policy's sampled trajectories (PlanTrajectoryScorer).
    # Only the rollout return carries them: they are not in aggregated_metrics or metrics_df.
    plan_metrics: list[MetricReturn] = dataclasses.field(default_factory=list)

    scenario_rule_report: dict | None = None

    def write_metrics(self, path: str) -> None:
        """Write the rollout metrics and its optional scenario rule report."""
        if self.metrics_df is not None and not self.metrics_df.is_empty():
            self.metrics_df.write_parquet(path)
            write_rollout_report(Path(path).parent, self.scenario_rule_report)
            logger.debug("Wrote per-rollout metrics to %s", path)


class ScenarioEvaluator:
    """
    Evaluates a completed scenario and returns metrics.

    This class provides a simple interface for the runtime to compute metrics
    for a completed scenario without needing to read data from disk.

    Example usage:

        # Create evaluator with config
        evaluator = ScenarioEvaluator(eval_config)

        # From runtime, after scenario completion:
        result = evaluator.evaluate(scenario_input)

        # Access results
        print(result.timestep_metrics)  # List[MetricReturn]
        print(result.aggregated_metrics)  # {"collision_any": 0.0, ...}
    """

    def __init__(self, cfg: EvalConfig) -> None:
        """
        Initialize the evaluator with configuration.

        Args:
            cfg: Evaluation configuration (controls which metrics to compute,
                 vehicle parameters, etc.)
        """
        self.cfg = cfg
        self._scorer_group = create_scorer_group(cfg, STANDARD_SCORERS)
        self._rule_scorer = ScenarioRulesScorer(cfg)
        self._plan_scorer = PlanTrajectoryScorer(cfg)

    def evaluate(
        self,
        scenario_input: ScenarioEvalInput,
        score_plans: bool = False,
        score_scene: bool = False,
    ) -> ScenarioEvalResult:
        """
        Evaluate a completed scenario from ScenarioEvalInput data.

        Args:
            scenario_input: Input data containing trajectories, metadata, etc.
            score_plans: Fill ``plan_metrics`` (when
                ``eval.plan_trajectories.enabled``). Only the runtime asks for them,
                because only the rollout return carries them.
            score_scene: Score the rollout as the run aggregation does. Adds the
                ``in_scoring_window`` series to ``timestep_metrics``: 1.0 at the
                timesteps the aggregation keeps, and all 0.0 for a rollout it lists
                as failed. Adds ``scene_score``, ``scene_score_progress`` and
                ``scene_score_passed`` to ``aggregated_metrics`` (when
                ``eval.scene_score.enabled``). Only the runtime asks for them, because
                only the rollout return carries them; run aggregation computes
                ``results-summary.json`` from ``metrics.parquet``.

        Returns:
            ScenarioEvalResult with per-timestep metrics and aggregated metrics.

        Note:
            If you need the SimulationResult (e.g., for video rendering), use
            SimulationResult.from_scenario_input(scenario_input, self.cfg) directly.
        """
        # Convert input to SimulationResult using factory method
        simulation_result = SimulationResult.from_scenario_input(
            scenario_input, self.cfg
        )

        # Compute timestep metrics directly using the scorer group
        rule_metrics, report = self._rule_scorer.calculate_with_report(
            simulation_result
        )
        timestep_metrics = [
            *self._scorer_group.calculate(simulation_result),
            *rule_metrics,
            *scenario_input.recorded_metrics,
        ]

        metric_names = [metric.name for metric in timestep_metrics]
        duplicate_names = sorted(
            name
            for name in set(metric_names)
            if metric_names.count(name) > 1
            or name in ("eval_relevant", "in_scoring_window")
        )
        if duplicate_names:
            raise ValueError(f"Duplicate metric names: {duplicate_names}")

        # Aggregate metrics over time
        aggregated_metrics = {m.name: m.aggregate() for m in timestep_metrics}

        # Create metrics dataframe with run metadata for aggregation
        scene_key = scene_from_proto(simulation_result.session_metadata.scene).scene_key
        rollout_id = simulation_result.session_metadata.session_uuid
        if report is not None:
            report.update(
                scene_key=scene_key,
                rollout_id=rollout_id,
                run_uuid=scenario_input.run_uuid,
            )

        # ``eval_relevant`` is an input of the aggregation and marks only where the
        # scoring window starts: 0.0 during the prerun / force-GT warmup phase,
        # 1.0 from the policy handover on. RemoveTimestepsBeforeEvent in the
        # aggregation pipeline uses it to discard warmup frames that produce
        # spurious metric events (see GitHub #59). When
        # ``remove_preengagement_timesteps`` is disabled, all values are 1.0 so
        # the modifier becomes a no-op. Where the window ends follows from the
        # metric events, so the window itself is an output of the aggregation:
        # ``in_scoring_window`` below.
        timestamps = simulation_result.timestamps_us.tolist()
        first_driven = simulation_result.first_driven_timestamp_us
        if (
            self.cfg.aggregation_modifiers.remove_preengagement_timesteps
            and first_driven is not None
        ):
            eval_relevant_values = [float(ts >= first_driven) for ts in timestamps]
        else:
            eval_relevant_values = [1.0] * len(timestamps)

        timestep_metrics.append(
            MetricReturn(
                name="eval_relevant",
                timestamps_us=timestamps,
                values=eval_relevant_values,
                valid=[True] * len(timestamps),
                time_aggregation=AggregationType.MAX,
            )
        )

        metrics_df = create_metrics_dataframe(
            metric_results=timestep_metrics,
            scene_key=scene_key,
            rollout_id=rollout_id,
            run_uuid=scenario_input.run_uuid,
            run_name=scenario_input.run_name,
        )

        if score_scene:
            # Aggregate the rollout as the run aggregation does for results-summary.json.
            processed = aggregate_and_write_metrics_results_txt(
                metrics_df,
                additional_modifiers=gt_corridor_modifiers(
                    self.cfg.aggregation_modifiers.max_dist_to_gt_trajectory
                ),
                allow_aggregation_with_failed_rollouts=True,
            )
            # The timesteps it keeps are the scoring window: from the first
            # ``eval_relevant`` timestep through the first event that ends it.
            scoring_window = set(processed.df_wide_modified["timestamps_us"])
            timestep_metrics.append(
                MetricReturn(
                    name="in_scoring_window",
                    timestamps_us=timestamps,
                    values=[float(ts in scoring_window) for ts in timestamps],
                    valid=[True] * len(timestamps),
                    time_aggregation=AggregationType.MAX,
                )
            )
            # Empty for an unknown metric outcome inside the window: the run
            # aggregation lists such a rollout as failed.
            if self.cfg.scene_score.enabled and not processed.df_wide_avg_t.is_empty():
                (row,) = processed.df_wide_avg_t.to_dicts()
                scene_score = score_rollout(row, self.cfg.scene_score)
                aggregated_metrics.update(
                    scene_score=scene_score.score,
                    scene_score_progress=scene_score.progress_score,
                    scene_score_passed=float(scene_score.failure_reason is None),
                )

        return ScenarioEvalResult(
            timestep_metrics=timestep_metrics,
            aggregated_metrics=aggregated_metrics,
            metrics_df=metrics_df,
            scenario_rule_report=report,
            plan_metrics=(
                self._plan_scorer.calculate(simulation_result) if score_plans else []
            ),
        )
