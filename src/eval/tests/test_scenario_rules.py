# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Behavioral coverage for directed crossings and incomplete evidence."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from eval.scenario_rules.core import (
    Control,
    EgoSample,
    SignalInterval,
    evaluate,
    load_annotations,
)


@pytest.fixture
def stop():
    return Control("stop", "stop_sign", [[0, -2], [0, 2]], 0, 0, "reviewed-test")


@pytest.fixture
def drive():
    # 10 Hz, 10 m/s; front bumper moves from -19 m through 8 m.
    return [
        EgoSample(i * 100_000, float(x), 0, 0, 0)
        for i, x in enumerate(np.arange(-21, 7))
    ]


def test_full_approach_without_stop_is_violation(stop, drive):
    events = evaluate(drive, 4, [stop])
    assert len(events) == 1
    assert events[0].status == "violation"
    assert events[0].timestamp_us == 1_900_000


def test_real_stop_passes_but_rolling_stop_does_not(stop):
    positions = list(np.arange(-21, -4, 1.0)) + [-4.0] * 8 + list(np.arange(-3, 7, 1.0))
    samples = [EgoSample(i * 100_000, x, 0, 0, 0) for i, x in enumerate(positions)]
    event = evaluate(samples, 4, [stop])[0]
    assert event.status == "pass"
    assert event.max_stop_duration_s >= 0.5
    rolling = [replace(s, x=s.x + i * 0.04) for i, s in enumerate(samples)]
    assert evaluate(rolling, 4, [stop])[0].status == "violation"


@pytest.mark.parametrize(
    ("stop_at", "step", "outcome"),
    [
        (-1.0, 1.0, "FULL_STOP"),
        (1.0, 1.0, "FULL_STOP"),
        (1.5, 0.5, "ROLLING_STOP"),
        (5.0, 1.0, "CROSSED_WAIT_LINE"),
        (6.0, 1.0, "DID_NOT_STOP"),
        (6.0, 0.5, "ROLLING_STOP"),
        (None, 0.5, "ROLLING_STOP"),  # exactly 2 m/s
        (None, 1.0, "DID_NOT_STOP"),
    ],
)
def test_stop_sign_outcome_uses_first_stop_and_depth(stop, stop_at, step, outcome):
    front = list(np.arange(-20.0, 18.0, step))
    if stop_at is not None:
        front.insert(front.index(stop_at), stop_at)
    samples = [EgoSample(i * 250_000, x - 2, 0, 0, 0) for i, x in enumerate(front)]
    (event,) = evaluate(samples, 4, [stop])
    assert event.stop_sign_outcome == outcome
    assert event.status == ("pass" if outcome == "FULL_STOP" else "violation")
    assert event.decision_timestamp_us >= event.crossing_time_bounds_us[1]
    if stop_at is not None and 0 < stop_at <= 5:
        assert event.decision_timestamp_us == (front.index(stop_at) + 1) * 250_000


def _red_light_events(stop, front):
    samples = [EgoSample(i * 250_000, x - 2, 0, 0, 0) for i, x in enumerate(front)]
    light = replace(
        stop,
        kind="traffic_light",
        signals=[SignalInterval(0, 10**9, "red", 1)],
    )
    return evaluate(samples, 4, [light])


@pytest.mark.parametrize(
    ("stop_at", "step", "outcome"),
    [
        (1.0, 1.0, "FULL_STOP"),
        (2.5, 0.5, "CROSSED_WAIT_LINE"),
        (3.0, 1.0, "CROSSED_WAIT_LINE"),
        (4.0, 1.0, "DID_NOT_STOP"),
        (None, 0.5, "ROLLING_STOP"),  # exactly 2 m/s
        (None, 1.0, "DID_NOT_STOP"),
    ],
)
def test_red_light_outcome_uses_first_stop_and_depth(stop, stop_at, step, outcome):
    front = list(np.arange(-20.0, 18.0, step))
    if stop_at is not None:
        front = front[: front.index(stop_at) + 1] + [stop_at] * 4
    (event,) = _red_light_events(stop, front)
    assert event.traffic_light_outcome == outcome
    assert event.stop_sign_outcome is None
    assert event.status == ("pass" if outcome == "FULL_STOP" else "violation")
    assert event.decision_timestamp_us >= event.crossing_time_bounds_us[1]


def test_red_departure_after_a_stop_has_unknown_turn_permission(stop):
    # Stop 1 m before the line for 1 s, then creep across at 1 m/s.
    front = [*np.arange(-20.0, -1.0, 1.0), *[-1.0] * 4, *np.arange(-1.0, 18.0, 0.25)]
    (event,) = _red_light_events(stop, front)
    assert (event.status, event.reason) == (
        "unknown",
        "turn_on_red_permission_unobserved",
    )
    assert event.traffic_light_outcome is None


def test_unconfirmed_incursion_has_no_outcome(stop, drive):
    (event,) = evaluate(drive[:21], 4, [stop])
    assert event.reason == "unconfirmed_line_incursion"
    assert event.stop_sign_outcome is None


def test_short_history_is_unknown_and_warmup_crossing_is_excluded(stop, drive):
    assert evaluate(drive[16:], 4, [stop])[0].status == "unknown"
    assert evaluate(drive, 4, [stop], first_driven_timestamp_us=2_000_000) == []


def test_no_crossing_is_not_a_pass(stop, drive):
    assert evaluate(drive[:10], 4, [stop]) == []


@pytest.mark.parametrize("change", [{"y": 5}, {"z": 10}, {"yaw_rad": np.pi}])
def test_other_lane_elevation_or_heading_is_not_scored(stop, drive, change):
    assert evaluate([replace(s, **change) for s in drive], 4, [stop]) == []


def test_reverse_traversal_does_not_trigger(stop, drive):
    reversed_path = [replace(s, x=drive[-1 - i].x) for i, s in enumerate(drive)]
    assert evaluate(reversed_path, 4, [stop]) == []


def test_half_second_pose_cadence(stop, drive):
    samples = drive[::5]
    (event,) = evaluate(samples, 4, [stop])
    assert event.stop_sign_outcome == "DID_NOT_STOP"

    light = replace(
        stop, kind="traffic_light", signals=[SignalInterval(0, 3_000_000, "red", 1)]
    )
    (event,) = evaluate(samples, 4, [light])
    assert event.traffic_light_outcome == "DID_NOT_STOP"

    light = replace(light, signals=[SignalInterval(1_800_000, 3_000_000, "red", 1)])
    (event,) = evaluate(samples, 4, [light])
    assert event.crossing_time_bounds_us == (1_500_000, 2_000_000)
    assert (event.status, event.reason) == (
        "unknown",
        "signal_uncertain_or_unsupported",
    )


@pytest.mark.parametrize(
    "state,status",
    [
        ("red", "violation"),
        ("green", "pass"),
        ("red_yellow", "violation"),
        ("flashing_yellow", "unknown"),
        ("yellow", "unknown"),
        ("unknown", "unknown"),
    ],
)
def test_signal_at_crossing(stop, drive, state, status):
    signal = replace(
        stop, kind="traffic_light", signals=[SignalInterval(0, 3_000_000, state, 1)]
    )
    assert evaluate(drive, 4, [signal])[0].status == status


def test_red_after_entry_is_not_a_violation(stop, drive):
    signal = replace(
        stop,
        kind="traffic_light",
        signals=[
            SignalInterval(0, 1_950_000, "green", 1),
            SignalInterval(1_950_000, 3_000_000, "red", 1),
        ],
    )
    assert evaluate(drive, 4, [signal])[0].status == "pass"


@pytest.mark.parametrize(
    "intervals",
    [
        [
            SignalInterval(0, 1_850_000, "green", 1),
            SignalInterval(1_850_000, 3_000_000, "red", 1),
        ],
        [
            SignalInterval(0, 1_850_000, "red", 1),
            SignalInterval(1_880_000, 3_000_000, "red", 1),
        ],
        [SignalInterval(0, 3_000_000, "red", 0.2)],
        [SignalInterval(0, 3_000_000, "red", 1, arrow="left")],
        [SignalInterval(0, 3_000_000, "green", 1, arrow="left")],
        [],
    ],
)
def test_uncertain_crossing_signal_is_unknown(stop, drive, intervals):
    signal = replace(stop, kind="traffic_light", signals=intervals)
    assert evaluate(drive, 4, [signal])[0].status == "unknown"


def test_interpolated_crossing_time(stop):
    samples = [EgoSample(0, -2.5, 0, 0, 0), EgoSample(100_000, -1.5, 0, 0, 0)]
    event = evaluate(samples, 4, [stop])[0]
    assert event.timestamp_us == 50_000
    assert event.crossing_time_bounds_us == (0, 100_000)


def test_duplicate_timestamps_and_invalid_annotations_fail(stop, drive, tmp_path):
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate([drive[0], drive[0]], 4, [stop])
    with pytest.raises(ValueError, match="perpendicular"):
        replace(stop, approach_heading_rad=np.pi / 2)
    with pytest.raises(ValueError, match="non-overlapping"):
        replace(
            stop,
            kind="traffic_light",
            signals=[
                SignalInterval(0, 10, "red", 1),
                SignalInterval(5, 20, "green", 1),
            ],
        )
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scenes": {"scene": {"artifact_id": "a", "controls": [asdict(stop)]}},
            }
        )
    )
    assert load_annotations(path, "scene", "a") == ([stop], [])
    with pytest.raises(ValueError, match="artifact_id"):
        load_annotations(path, "scene", "different")
    with pytest.raises(KeyError):
        load_annotations(path, "unannotated-scene", "a")


def test_scorer_is_opt_in_and_uses_actual_unshrunk_ego(
    default_eval_config, tmp_path, stop
):
    from alpasim_grpc.v0.logging_pb2 import RolloutMetadata

    from eval.data import RAABB, RenderableTrajectory
    from eval.scorers.scenario_rules import ScenarioRulesScorer

    assert ScenarioRulesScorer(default_eval_config).calculate(None) == []
    # Nonzero shrinkage must not move the physical front bumper used for scoring.
    from types import SimpleNamespace

    from alpasim_utils.geometry import Pose, Trajectory

    default_eval_config.vehicle.vehicle_shrink_factor = 0.5
    ego = RenderableTrajectory.from_trajectory(
        Trajectory.from_poses(
            np.array([0, 100_000], dtype=np.uint64),
            [
                Pose(
                    position=np.array([x, 0, 0]),
                    quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
                )
                for x in (-2.5, -1.5)
            ],
        ),
        RAABB(2, 1, 1, 0),
    )
    result = SimpleNamespace(
        session_metadata=RolloutMetadata.SessionMetadata(
            scene={"source": {"clip": {"clip_id": "clip", "usdz_uuid": "artifact"}}}
        ),
        actor_trajectories={"EGO": ego},
        first_driven_timestamp_us=None,
    )
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scenes": {
                    "clip@t0=AUTO": {
                        "artifact_id": "artifact",
                        "controls": [asdict(stop)],
                    }
                },
            }
        )
    )
    default_eval_config.scorers.scenario_rules.annotations_path = str(path)
    metrics, report = ScenarioRulesScorer(default_eval_config).calculate_with_report(
        result
    )
    unknown = next(
        m for m in metrics if m.name == "scenario_rules_stop_sign_unknown_crossings"
    )
    assert unknown.values == [0, 1]
    assert report["events"][0]["timestamp_us"] == 50_000
    assert report["counts"] == {"pass": 0, "violation": 0, "unknown": 1}
    violation = next(
        m for m in metrics if m.name == "scenario_rules_stop_sign_violation_any"
    )
    assert not any(violation.valid)

    # The same bracket inside a confirmed hold generates a pulse on the later sample.
    gate = {
        **asdict(stop),
        "kind": "entry_prohibition",
        "shared_clock_evidence": "original clip",
        "hold_intervals": [{"start_us": 0, "end_us": 100_001}],
    }
    doc = json.loads(path.read_text())
    doc["schema_version"] = 2
    doc["scenes"]["clip@t0=AUTO"]["controls"] = [gate]
    path.write_text(json.dumps(doc))
    metric = next(
        m
        for m in ScenarioRulesScorer(default_eval_config).calculate(result)
        if m.name == "scenario_rules_entry_prohibition_violation"
    )
    assert metric.values == [0, 1]
    assert metric.timestamps_us == [0, 100_000]
    assert metric.time_aggregation.value == "max"


def test_two_stop_signs_emit_penalties_at_their_decision_times(
    default_eval_config, tmp_path, stop
):
    from types import SimpleNamespace

    from alpasim_grpc.v0.logging_pb2 import RolloutMetadata

    from eval.data import AggregationType
    from eval.scorers.scenario_rules import ScenarioRulesScorer

    # Roll through the first line at 2 m/s, then stop 2 m beyond the second.
    front = [*np.arange(-20, 20, 0.5), *range(20, 45)]
    front.insert(front.index(42), 42)
    timestamps = np.arange(len(front)) * 250_000
    ego = SimpleNamespace(
        raabb=SimpleNamespace(size_x=4),
        timestamps_us=timestamps,
        positions=np.column_stack((np.array(front) - 2, np.zeros((len(front), 2)))),
        yaws=np.zeros(len(front)),
    )
    second = replace(stop, id="second", line_xy=[[40, -2], [40, 2]])
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scenes": {
                    "clip@t0=AUTO": {
                        "artifact_id": "artifact",
                        "controls": [asdict(stop), asdict(second)],
                    }
                },
            }
        )
    )
    default_eval_config.vehicle.vehicle_shrink_factor = 0
    default_eval_config.scorers.scenario_rules.annotations_path = str(path)
    result = SimpleNamespace(
        session_metadata=RolloutMetadata.SessionMetadata(
            scene={"source": {"clip": {"clip_id": "clip", "usdz_uuid": "artifact"}}}
        ),
        actor_trajectories={"EGO": ego},
        first_driven_timestamp_us=None,
    )
    metrics, report = ScenarioRulesScorer(default_eval_config).calculate_with_report(
        result
    )
    metric = next(m for m in metrics if m.name == "scenario_rules_stop_sign_penalty")
    assert metric.time_aggregation == AggregationType.MAX
    events = report["events"]
    assert [e["stop_sign_outcome"] for e in events] == [
        "ROLLING_STOP",
        "CROSSED_WAIT_LINE",
    ]
    assert [
        (ts, value)
        for ts, value in zip(metric.timestamps_us, metric.values, strict=True)
        if value
    ] == [
        (events[0]["decision_timestamp_us"], 0.10),
        (events[1]["decision_timestamp_us"], 0.15),
    ]


def test_stop_outside_allowed_distance_does_not_count(stop):
    positions = (
        list(np.arange(-21, -9, 1.0)) + [-9.0] * 10 + list(np.arange(-8, 7, 1.0))
    )
    samples = [EgoSample(i * 100_000, x, 0, 0, 0) for i, x in enumerate(positions)]
    assert evaluate(samples, 4, [stop])[0].status == "violation"


def test_observed_stop_counts_with_irregular_pose_intervals(stop):
    positions = list(np.arange(-21, -4, 1.0)) + [-4.0] * 8 + list(np.arange(-3, 7, 1.0))
    samples = [EgoSample(i * 100_000, x, 0, 0, 0) for i, x in enumerate(positions)]
    samples = [
        replace(s, timestamp_us=s.timestamp_us + (400_000 if i >= 25 else 0))
        for i, s in enumerate(samples)
    ]
    assert evaluate(samples, 4, [stop])[0].stop_sign_outcome == "FULL_STOP"


def test_cli_score_is_portable_and_reports_evidence(stop, drive, tmp_path):
    import subprocess
    import sys

    signal = replace(
        stop, kind="traffic_light", signals=[SignalInterval(0, 3_000_000, "red", 1)]
    )
    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "scene_key": "scene",
                "artifact_id": "artifact",
                "rollout_id": "test",
                "ego_length_m": 4,
                "first_driven_timestamp_us": None,
                "samples": [asdict(s) for s in drive],
                "frames": [{"timestamp_us": 1_900_000, "path": "frames/crossing.jpg"}],
            }
        )
    )
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scenes": {
                    "scene": {
                        "artifact_id": "artifact",
                        "controls": [
                            dict(
                                asdict(signal),
                                signal_clock={"shared_clock_evidence": "test clock"},
                            )
                        ],
                    }
                },
            }
        )
    )
    report = tmp_path / "report.json"
    script = (
        "import sys; from eval.scenario_rules.__main__ import main; main(); "
        "assert 'eval.data' not in sys.modules; "
        "assert 'alpasim_utils' not in sys.modules"
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "score",
            "--bundle",
            str(bundle),
            "--annotations",
            str(annotations),
            "--output",
            str(report),
        ],
        check=True,
    )
    result = json.loads(report.read_text())
    assert result["counts"] == {"pass": 0, "violation": 1, "unknown": 0}
    assert result["evaluated_fraction"] == 1
    assert result["events"][0]["evidence_frames"] == [
        {"timestamp_us": 1_900_000, "path": "frames/crossing.jpg"}
    ]


@pytest.mark.parametrize(
    ("bounds", "status"),
    [
        ((1_800_000, 1_900_001), "violation"),
        ((1_800_000, 1_900_000), "unknown"),
        ((1_850_000, 2_000_000), "unknown"),
        ((100_000, 500_000), "unknown"),
    ],
)
def test_entry_requires_observed_hold_over_entire_crossing(stop, drive, bounds, status):
    control = Control.from_dict(
        {
            **asdict(stop),
            "kind": "entry_prohibition",
            "shared_clock_evidence": "original clip",
            "hold_intervals": [{"start_us": bounds[0], "end_us": bounds[1]}],
        }
    )
    (event,) = evaluate(drive, 4, [control])
    assert event.status == status
    assert evaluate([replace(s, y=3) for s in drive], 4, [control]) == []
    assert evaluate(drive, 4, [control], first_driven_timestamp_us=1_850_000) == []
    assert (
        evaluate(drive[:16] + drive[19:], 4, [control])[0].reason
        == "no_confirmed_hold_over_crossing"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"hold_intervals": []},
        {"shared_clock_evidence": None},
        {"hold_intervals": [{"start_us": 4, "end_us": 2}]},
        {
            "hold_intervals": [
                {"start_us": 1, "end_us": 5},
                {"start_us": 4, "end_us": 8},
            ]
        },
        {"kind": "stop_sign"},
    ],
)
def test_invalid_hold_annotation_rejected(stop, changes):
    with pytest.raises(ValueError):
        Control.from_dict(
            {
                **asdict(stop),
                "kind": "entry_prohibition",
                "shared_clock_evidence": "original clip",
                "hold_intervals": [{"start_us": 1, "end_us": 5}],
                **changes,
            }
        )


def test_score_output_cannot_overwrite_input_via_symlink(tmp_path):
    from argparse import Namespace

    from eval.scenario_rules.__main__ import score_bundle

    registry = tmp_path / "registry.json"
    registry.write_text("{}")
    alias = tmp_path / "output.json"
    alias.symlink_to(registry)
    (tmp_path / "bundle.json").write_text("{}")
    with pytest.raises(ValueError, match="distinct"):
        score_bundle(
            Namespace(
                bundle=tmp_path / "bundle.json",
                annotations=registry,
                thresholds=None,
                output=alias,
            )
        )
    assert registry.read_text() == "{}"


def test_red_light_penalty_metric_is_emitted_at_the_decision_time(
    default_eval_config, tmp_path, stop
):
    from types import SimpleNamespace

    from alpasim_grpc.v0.logging_pb2 import RolloutMetadata

    from eval.data import AggregationType
    from eval.scorers.scenario_rules import ScenarioRulesScorer

    # Roll through a red light at 2 m/s: a rolling stop, which is a full penalty.
    front = list(np.arange(-20, 25, 0.5))
    timestamps = np.arange(len(front)) * 250_000
    ego = SimpleNamespace(
        raabb=SimpleNamespace(size_x=4),
        timestamps_us=timestamps,
        positions=np.column_stack((np.array(front) - 2, np.zeros((len(front), 2)))),
        yaws=np.zeros(len(front)),
    )
    light = replace(
        stop, kind="traffic_light", signals=[SignalInterval(0, 10**9, "red", 1)]
    )
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scenes": {
                    "clip@t0=AUTO": {
                        "artifact_id": "artifact",
                        "controls": [
                            dict(
                                asdict(light),
                                signal_clock={"shared_clock_evidence": "test clock"},
                            )
                        ],
                    }
                },
            }
        )
    )
    default_eval_config.vehicle.vehicle_shrink_factor = 0
    default_eval_config.scorers.scenario_rules.annotations_path = str(path)
    result = SimpleNamespace(
        session_metadata=RolloutMetadata.SessionMetadata(
            scene={"source": {"clip": {"clip_id": "clip", "usdz_uuid": "artifact"}}}
        ),
        actor_trajectories={"EGO": ego},
        first_driven_timestamp_us=None,
    )
    metrics, report = ScenarioRulesScorer(default_eval_config).calculate_with_report(
        result
    )
    metric = next(
        m for m in metrics if m.name == "scenario_rules_traffic_light_penalty"
    )
    assert metric.time_aggregation == AggregationType.MAX
    (event,) = report["events"]
    assert event["traffic_light_outcome"] == "ROLLING_STOP"
    assert [
        (ts, value)
        for ts, value in zip(metric.timestamps_us, metric.values, strict=True)
        if value
    ] == [(event["decision_timestamp_us"], 1.0)]


def test_stopping_on_red_does_not_authorize_departure(stop):
    front = [*range(-20, 1), 0, 0, 0, *range(1, 9)]
    (event,) = _red_light_events(stop, front)
    assert (event.status, event.traffic_light_outcome) == ("violation", "DID_NOT_STOP")
    # Change to green while stationary, before the same departure.
    light = replace(
        stop,
        kind="traffic_light",
        signals=[
            SignalInterval(0, 5_500_000, "red", 1),
            SignalInterval(5_500_000, 10_000_000, "green", 1),
        ],
    )
    samples = [EgoSample(i * 250_000, x - 2, 0, 0, 0) for i, x in enumerate(front)]
    (event,) = evaluate(samples, 4, [light])
    assert (event.status, event.reason) == ("pass", "cleared_on_green")
    (event,) = evaluate(samples, 4, [replace(light, signals=light.signals[:1])])
    assert event.status == "unknown"


@pytest.mark.parametrize("red", [False, True])
def test_truncated_departure_can_still_be_a_late_stop(stop, red):
    control = (
        replace(
            stop, kind="traffic_light", signals=[SignalInterval(0, 10**9, "red", 1)]
        )
        if red
        else stop
    )
    samples = [
        EgoSample(i * 250_000, x - 2, 0, 0, 0) for i, x in enumerate(range(-20, 3))
    ]
    (event,) = evaluate(samples, 4, [control])
    assert (event.status, event.reason) == ("unknown", "incomplete_departure")
    (event,) = evaluate(
        [
            *samples,
            replace(samples[-1], timestamp_us=samples[-1].timestamp_us + 250_000),
        ],
        4,
        [control],
    )
    assert (
        event.stop_sign_outcome or event.traffic_light_outcome
    ) == "CROSSED_WAIT_LINE"


@pytest.mark.parametrize("red", [False, True])
def test_later_sample_gap_preserves_confirmed_run(stop, red):
    control = (
        replace(
            stop, kind="traffic_light", signals=[SignalInterval(0, 10**9, "red", 1)]
        )
        if red
        else stop
    )
    samples = [
        EgoSample(i * 250_000, x - 2, 0, 0, 0) for i, x in enumerate(range(-20, 8))
    ]
    (event,) = evaluate(samples, 4, [control])
    assert (event.stop_sign_outcome or event.traffic_light_outcome) == "DID_NOT_STOP"
    assert evaluate(
        [
            *samples,
            replace(samples[-1], timestamp_us=samples[-1].timestamp_us + 500_000),
        ],
        4,
        [control],
    ) == [event]


def test_red_light_departure_along_the_line_after_a_late_stop(stop):
    # Front bumper stops 2 m past the line, then travels 20 m parallel to it.
    positions = (
        [(x, 0) for x in range(-20, 3)] + [(2, 0)] * 4 + [(2, y) for y in range(1, 21)]
    )
    samples = [
        EgoSample(i * 250_000, x - 2, y, 0, 0) for i, (x, y) in enumerate(positions)
    ]
    green_at = 25 * 250_000
    red = replace(
        stop, kind="traffic_light", signals=[SignalInterval(0, 10**9, "red", 1)]
    )
    (event,) = evaluate(samples, 4, [red])
    assert event.traffic_light_outcome == "DID_NOT_STOP"
    green = replace(
        red,
        signals=[
            SignalInterval(0, green_at, "red", 1),
            SignalInterval(green_at, 10**9, "green", 1),
        ],
    )
    (event,) = evaluate(samples, 4, [green])
    assert event.traffic_light_outcome == "CROSSED_WAIT_LINE"


def test_partial_red_penalty_survives_cutoff_before_full_penalty(stop):
    from eval.scenario_rules.core import TRAFFIC_LIGHT_PENALTIES
    from eval.scorers.scenario_rules import _penalty_metric

    front = [*range(-20, 3), 2, *range(3, 10)]
    control = replace(
        stop, kind="traffic_light", signals=[SignalInterval(0, 10**9, "red", 1)]
    )
    penalties = TRAFFIC_LIGHT_PENALTIES
    initial_penalty = 0.15
    timestamps = [i * 250_000 for i in range(len(front))]
    samples = [
        EgoSample(ts, x - 2, 0, 0, 0) for ts, x in zip(timestamps, front, strict=True)
    ]
    (event,) = evaluate(samples, 4, [control])
    outcome = event.traffic_light_outcome
    metric = _penalty_metric("penalty", timestamps, [(event, outcome)], penalties)
    assert [
        (ts, value)
        for ts, value in zip(timestamps, metric.values, strict=True)
        if value
    ] == [
        (event.first_decision_timestamp_us, initial_penalty),
        (event.decision_timestamp_us, 1),
    ]
    first = timestamps.index(event.first_decision_timestamp_us)
    (truncated,) = evaluate(samples[: first + 1], 4, [control])
    assert (
        penalties[truncated.traffic_light_outcome or truncated.stop_sign_outcome]
        == initial_penalty
    )


def test_fast_crossing_cannot_earn_a_rolling_stop_by_braking_afterward(stop):
    front = [*range(-20, 2), 1.25, *range(2, 10)]
    samples = [EgoSample(i * 250_000, x - 2, 0, 0, 0) for i, x in enumerate(front)]
    assert evaluate(samples, 4, [stop])[0].stop_sign_outcome == "DID_NOT_STOP"


def test_lane_change_with_observed_approach_is_evaluated(stop, drive):
    samples = [replace(s, y=float(np.clip(-s.x - 4, 0, 4))) for s in drive]
    assert evaluate(samples, 4, [stop])[0].stop_sign_outcome == "DID_NOT_STOP"


def test_jitter_in_a_signal_gap_preserves_subsequent_red_departure(stop):
    front = [*range(-20, 3), 2, 2.001, 2, *range(3, 10)]
    red = replace(
        stop,
        kind="traffic_light",
        signals=[
            SignalInterval(0, 24 * 250_000, "red", 1),
            SignalInterval(25 * 250_000, 10**9, "red", 1),
        ],
    )
    samples = [EgoSample(i * 250_000, x - 2, 0, 0, 0) for i, x in enumerate(front)]
    (event,) = evaluate(samples, 4, [red])
    assert event.traffic_light_outcome == "DID_NOT_STOP"
    assert event.earlier_penalties[0].outcome == "CROSSED_WAIT_LINE"
