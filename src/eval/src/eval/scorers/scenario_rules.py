# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Opt-in scenario rule metrics using reviewed scene annotations."""

import numpy as np
from alpasim_utils.types import scene_from_proto

from eval.data import AggregationType, MetricReturn, SimulationResult
from eval.scenario_rules.core import (
    STOP_SIGN_PENALTIES,
    TRAFFIC_LIGHT_PENALTIES,
    EgoSample,
    Event,
    StopOutcome,
    Thresholds,
    evaluate,
    load_annotations,
    make_report,
)
from eval.scenario_rules.reports import snapshot_digest
from eval.schema import EvalConfig
from eval.scorers.base import Scorer


def trajectory_samples(trajectory) -> list[EgoSample]:
    """Use actual AABB-center poses without temporal resampling."""
    return [
        EgoSample(int(ts), float(p[0]), float(p[1]), float(p[2]), float(yaw))
        for ts, p, yaw in zip(
            trajectory.timestamps_us, trajectory.positions, trajectory.yaws, strict=True
        )
    ]


def _penalty_metric(
    name: str,
    timestamps: list[int],
    graded_events: list[tuple[Event, StopOutcome | None]],
    penalties: dict[StopOutcome, float],
) -> MetricReturn:
    """The worst penalty confirmed at each decision time."""
    values = np.zeros(len(timestamps))
    for event, outcome in graded_events:
        if outcome is not None:
            for observation in event.earlier_penalties:
                index = np.searchsorted(timestamps, observation.timestamp_us)
                values[index] = max(values[index], penalties[observation.outcome])
            index = np.searchsorted(timestamps, event.decision_timestamp_us)
            values[index] = max(values[index], penalties[outcome])
    return MetricReturn(
        name=name,
        timestamps_us=timestamps,
        values=values.tolist(),
        valid=[True] * len(timestamps),
        time_aggregation=AggregationType.MAX,
    )


class ScenarioRulesScorer(Scorer):
    """Evaluate annotated crossings and regions during closed loop."""

    def __init__(self, cfg: EvalConfig) -> None:
        super().__init__(cfg)
        self.annotations_path = cfg.scorers.scenario_rules.annotations_path
        self.required = self.annotations_path is not None
        self.thresholds = Thresholds(**cfg.scorers.scenario_rules.thresholds)
        if self.annotations_path and cfg.vehicle.vehicle_shrink_factor == 1:
            raise ValueError("Scenario rules require a nonzero ego bounding box")

    def calculate(self, simulation_result: SimulationResult) -> list[MetricReturn]:
        metrics, _ = self.calculate_with_report(simulation_result)
        return metrics

    def calculate_with_report(
        self, simulation_result: SimulationResult
    ) -> tuple[list[MetricReturn], dict | None]:
        if self.annotations_path is None:
            return [], None
        scene = scene_from_proto(simulation_result.session_metadata.scene)
        controls, regions = load_annotations(
            self.annotations_path,
            scene.scene_key,
            scene.source.usdz_uuid,
        )
        if not controls and not regions:
            return [], None
        ego = simulation_result.actor_trajectories["EGO"]
        if ego.raabb is None:
            raise ValueError("Scenario rules require ego dimensions")
        samples = trajectory_samples(ego)
        events = evaluate(
            samples,
            ego.raabb.size_x / (1 - self.cfg.vehicle.vehicle_shrink_factor),
            controls,
            self.thresholds,
            simulation_result.first_driven_timestamp_us,
        )
        report = make_report(events, controls, self.thresholds)
        report["snapshot_sha256"] = snapshot_digest(self.annotations_path)
        timestamps = [s.timestamp_us for s in samples]
        metrics = []
        if any(region.kind == "keep_out" for region in regions):
            from eval.scenario_rules.regions import classify_regions

            scale = 1 - self.cfg.vehicle.vehicle_shrink_factor
            rows = classify_regions(
                samples,
                ego.raabb.size_x / scale,
                ego.raabb.size_y / scale,
                regions,
                simulation_result.first_driven_timestamp_us,
                self.thresholds.max_elevation_delta_m,
            )
            report["keep_out_overlaps"] = [
                row for row in rows if row["keep_out_overlap_m2"]
            ]
            if rows:
                metrics.append(
                    MetricReturn(
                        name="scenario_rules_keep_out_overlap_m2",
                        timestamps_us=[r["timestamp_us"] for r in rows],
                        values=[
                            max(r["keep_out_overlap_m2"].values(), default=0.0)
                            for r in rows
                        ],
                        valid=[True] * len(rows),
                        time_aggregation=AggregationType.MAX,
                    )
                )
        if any(c.kind == "entry_prohibition" for c in controls):
            confirmed = {
                e.crossing_time_bounds_us[1]
                for e in events
                if e.rule == "entry_prohibition" and e.status == "violation"
            }
            metrics.append(
                MetricReturn(
                    name="scenario_rules_entry_prohibition_violation",
                    timestamps_us=timestamps,
                    values=[float(ts in confirmed) for ts in timestamps],
                    valid=[True] * len(timestamps),
                    time_aggregation=AggregationType.MAX,
                )
            )
        if any(c.kind == "stop_sign" for c in controls):
            metrics.append(
                _penalty_metric(
                    "scenario_rules_stop_sign_penalty",
                    timestamps,
                    [(e, e.stop_sign_outcome) for e in events],
                    STOP_SIGN_PENALTIES,
                )
            )
        if any(c.kind == "traffic_light" for c in controls):
            metrics.append(
                _penalty_metric(
                    "scenario_rules_traffic_light_penalty",
                    timestamps,
                    [(e, e.traffic_light_outcome) for e in events],
                    TRAFFIC_LIGHT_PENALTIES,
                )
            )
        for rule in sorted({c.kind for c in controls} & {"stop_sign", "traffic_light"}):
            rule_events = [event for event in events if event.rule == rule]
            for status_group, statuses in (
                ("violation_any", {"violation"}),
                ("evaluated_crossings", {"pass", "violation"}),
                ("unknown_crossings", {"unknown"}),
            ):
                values = np.zeros(len(timestamps))
                for event in rule_events:
                    if event.status in statuses:
                        values[
                            np.searchsorted(
                                timestamps,
                                event.first_decision_timestamp_us,
                            )
                        ] += 1
                values = np.cumsum(values)
                if status_group == "violation_any":
                    values = np.minimum(values, 1)
                    valid = [
                        any(
                            e.status != "unknown"
                            and e.first_decision_timestamp_us <= ts
                            for e in rule_events
                        )
                        for ts in timestamps
                    ]
                else:
                    valid = [True] * len(timestamps)
                metrics.append(
                    MetricReturn(
                        name=f"scenario_rules_{rule}_{status_group}",
                        timestamps_us=timestamps,
                        values=values.tolist(),
                        valid=valid,
                        time_aggregation=AggregationType.MAX,
                    )
                )
        return metrics, report
