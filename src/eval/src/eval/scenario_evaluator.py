# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
Provides a ScenarioEvaluator class that can be called externally by the runtime
to compute metrics for a completed scenario without needing to read from disk.
"""

from __future__ import annotations

import dataclasses
import logging

import polars as pl
from alpasim_utils.types import scene_from_proto

from eval.data import (
    AggregationType,
    MetricReturn,
    ScenarioEvalInput,
    SimulationResult,
    create_metrics_dataframe,
)
from eval.schema import EvalConfig
from eval.scorers import create_scorer_group
from eval.scorers.candidate_trajectory import CandidateTrajectoryScorer

logger = logging.getLogger("alpasim_eval")


@dataclasses.dataclass
class ScenarioEvalResult:
    """
    Result of evaluating a scenario.

    Contains both per-timestep metrics and aggregated metrics.
    """

    # Per-timestep metrics
    timestep_metrics: list[MetricReturn]

    # Aggregated metrics (dict of metric_name -> aggregated_value)
    aggregated_metrics: dict[str, float]

    # Raw polars dataframe with all metric data (for further processing)
    metrics_df: pl.DataFrame | None = None

    # Per-plan series of the policy's sampled trajectories (CandidateTrajectoryScorer).
    # Only the rollout return carries them: they are not in aggregated_metrics or metrics_df.
    candidate_metrics: list[MetricReturn] = dataclasses.field(default_factory=list)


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
        self._scorer_group = create_scorer_group(cfg)
        self._candidate_scorer = CandidateTrajectoryScorer(cfg)

    def evaluate(
        self, scenario_input: ScenarioEvalInput, score_candidates: bool = False
    ) -> ScenarioEvalResult:
        """
        Evaluate a completed scenario from ScenarioEvalInput data.

        Args:
            scenario_input: Input data containing trajectories, metadata, etc.
            score_candidates: Fill ``candidate_metrics`` (when
                ``eval.candidate_trajectories.enabled``). Only the runtime asks for them,
                because only the rollout return carries them.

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
        timestep_metrics = [
            *self._scorer_group.calculate(simulation_result),
            *scenario_input.recorded_metrics,
        ]

        metric_names = [metric.name for metric in timestep_metrics]
        duplicate_names = sorted(
            name
            for name in set(metric_names)
            if metric_names.count(name) > 1 or name == "eval_relevant"
        )
        if duplicate_names:
            raise ValueError(f"Duplicate metric names: {duplicate_names}")

        # Aggregate metrics over time
        aggregated_metrics = {m.name: m.aggregate() for m in timestep_metrics}

        # Create metrics dataframe with run metadata for aggregation
        scene_key = scene_from_proto(simulation_result.session_metadata.scene).scene_key
        rollout_id = simulation_result.session_metadata.session_uuid

        # Per-timestep ``eval_relevant`` flag: marks whether each timestep
        # should be considered for metric aggregation.  False during the
        # prerun / force-GT warmup phase, True afterward.  Used by
        # RemoveTimestepsBeforeEvent in the aggregation pipeline to discard
        # warmup frames that produce spurious metric events (see GitHub #59).
        # When ``remove_preengagement_timesteps`` is disabled, all values are
        # True so the modifier becomes a no-op.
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

        return ScenarioEvalResult(
            timestep_metrics=timestep_metrics,
            aggregated_metrics=aggregated_metrics,
            metrics_df=metrics_df,
            candidate_metrics=(
                self._candidate_scorer.calculate(simulation_result)
                if score_candidates
                else []
            ),
        )
