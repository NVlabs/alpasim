# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Geometry and temporal checks shared by saved-rollout and runtime evaluation."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class SignalInterval:
    start_us: int
    end_us: int
    state: Literal["red", "green", "yellow", "red_yellow", "flashing_yellow", "unknown"]
    confidence: float
    arrow: Literal["left", "right", "straight"] | None = None

    def __post_init__(self) -> None:
        if type(self.start_us) is not int or type(self.end_us) is not int:
            raise ValueError("Signal bounds must be integer source timestamps")
        if self.end_us <= self.start_us:
            raise ValueError("Signal intervals must have positive duration")
        if self.state not in {
            "red",
            "green",
            "yellow",
            "red_yellow",
            "flashing_yellow",
            "unknown",
        }:
            raise ValueError(f"Unsupported signal state: {self.state}")
        if self.arrow not in {None, "left", "right", "straight"}:
            raise ValueError(f"Unsupported signal arrow: {self.arrow}")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Signal confidence must be in [0, 1]")


StopOutcome = Literal["FULL_STOP", "ROLLING_STOP", "CROSSED_WAIT_LINE", "DID_NOT_STOP"]
STOP_SIGN_PENALTIES: dict[StopOutcome, float] = {
    "FULL_STOP": 0.0,
    "ROLLING_STOP": 0.10,
    "CROSSED_WAIT_LINE": 0.15,
    "DID_NOT_STOP": 1.0,
}
# Entering on red without stopping is running the light, so a rolling stop
# carries the same penalty as not stopping.
TRAFFIC_LIGHT_PENALTIES: dict[StopOutcome, float] = {
    "FULL_STOP": 0.0,
    "ROLLING_STOP": 1.0,
    "CROSSED_WAIT_LINE": 0.15,
    "DID_NOT_STOP": 1.0,
}


@dataclass(frozen=True)
class HoldInterval:
    start_us: int
    end_us: int

    def __post_init__(self) -> None:
        if type(self.start_us) is not int or type(self.end_us) is not int:
            raise ValueError("Hold bounds must be integer source timestamps")
        if self.end_us <= self.start_us:
            raise ValueError("Hold intervals must have positive duration")


@dataclass(frozen=True)
class Control:
    id: str
    kind: Literal["stop_sign", "traffic_light", "entry_prohibition"]
    # Local/world coordinates shared with the actual simulated ego poses.
    line_xy: list[list[float]]
    approach_heading_rad: float
    elevation_m: float
    source: str
    signals: list[SignalInterval] = field(default_factory=list)
    hold_intervals: list[HoldInterval] = field(default_factory=list)
    shared_clock_evidence: str | None = None

    @classmethod
    def from_dict(cls, entry: dict) -> Control:
        return cls(
            **{
                **entry,
                "signals": [SignalInterval(**s) for s in entry.get("signals", [])],
                "hold_intervals": [
                    HoldInterval(**h) for h in entry.get("hold_intervals", [])
                ],
            }
        )

    def __post_init__(self) -> None:
        line = np.asarray(self.line_xy, dtype=float)
        if line.shape != (2, 2) or not np.isfinite(line).all():
            raise ValueError("line_xy must contain two finite XY endpoints")
        if np.linalg.norm(line[1] - line[0]) < 0.1:
            raise ValueError("Stop line must be at least 0.1 m long")
        if not self.id or not self.source:
            raise ValueError("Control id and annotation source are required")
        if self.kind not in {"stop_sign", "traffic_light", "entry_prohibition"}:
            raise ValueError(f"Unsupported control kind: {self.kind}")
        if not math.isfinite(self.approach_heading_rad) or not math.isfinite(
            self.elevation_m
        ):
            raise ValueError("Heading and elevation must be finite")
        normal = np.array(
            [math.cos(self.approach_heading_rad), math.sin(self.approach_heading_rad)]
        )
        tangent = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
        if abs(float(normal @ tangent)) > 0.3:
            raise ValueError(
                "Approach heading must be approximately perpendicular to stop line"
            )
        if self.kind == "entry_prohibition":
            if not (
                self.hold_intervals
                and isinstance(self.shared_clock_evidence, str)
                and self.shared_clock_evidence.strip()
            ):
                raise ValueError(
                    "An entry prohibition requires observed holds and shared clock evidence"
                )
            for prev, curr in zip(self.hold_intervals, self.hold_intervals[1:]):
                if prev.end_us > curr.start_us:
                    raise ValueError(
                        "Hold intervals must be sorted and non-overlapping"
                    )
        elif self.hold_intervals or self.shared_clock_evidence is not None:
            raise ValueError("Only entry prohibitions support hold intervals")
        if self.kind != "traffic_light" and self.signals:
            raise ValueError("Only traffic lights support signal intervals")
        for prev, curr in zip(self.signals, self.signals[1:]):
            if prev.end_us > curr.start_us:
                raise ValueError("Signal intervals must be sorted and non-overlapping")


@dataclass(frozen=True)
class Thresholds:
    stop_speed_mps: float = 0.3
    rolling_speed_mps: float = 2.0
    stop_line_tolerance_m: float = 1.0
    max_late_stop_distance_m: float = 5.0
    red_light_max_late_stop_distance_m: float = 3.0
    departure_distance_m: float = 15.0
    stop_distance_m: float = 5.0
    approach_distance_m: float = 15.0
    min_signal_confidence: float = 0.9
    max_elevation_delta_m: float = 2.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.min_signal_confidence > 1:
            raise ValueError("min_signal_confidence must be <= 1")
        if self.stop_speed_mps >= self.rolling_speed_mps:
            raise ValueError("rolling_speed_mps must exceed stop_speed_mps")
        if self.stop_line_tolerance_m >= self.max_late_stop_distance_m:
            raise ValueError(
                "max_late_stop_distance_m must exceed stop_line_tolerance_m"
            )
        if self.red_light_max_late_stop_distance_m <= self.stop_line_tolerance_m:
            raise ValueError(
                "red_light_max_late_stop_distance_m must exceed stop_line_tolerance_m"
            )
        if (
            max(self.max_late_stop_distance_m, self.red_light_max_late_stop_distance_m)
            >= self.departure_distance_m
        ):
            raise ValueError(
                "departure_distance_m must exceed the maximum late stop distances"
            )
        if self.stop_distance_m > self.approach_distance_m:
            raise ValueError("stop_distance_m must not exceed approach_distance_m")


@dataclass(frozen=True)
class EgoSample:
    timestamp_us: int
    x: float
    y: float
    z: float
    yaw_rad: float


@dataclass(frozen=True)
class PenaltyObservation:
    timestamp_us: int
    outcome: StopOutcome


@dataclass(frozen=True)
class Event:
    control_id: str
    rule: str
    timestamp_us: int
    status: Literal["pass", "violation", "unknown"]
    reason: str
    source: str
    crossing_time_bounds_us: tuple[int, int]
    max_stop_duration_s: float
    decision_timestamp_us: int
    signal_state: str | None = None
    stop_sign_outcome: StopOutcome | None = None
    traffic_light_outcome: StopOutcome | None = None
    earlier_penalties: tuple[PenaltyObservation, ...] = ()

    @property
    def first_decision_timestamp_us(self) -> int:
        """When this crossing first became countable, including a confirmed partial penalty."""
        return (
            self.earlier_penalties[0].timestamp_us
            if self.earlier_penalties
            else self.decision_timestamp_us
        )


def load_annotations(path: str | Path, scene_key: str, artifact_id: str):
    """Load rules for a rollout from a collection directory or an explicit sidecar."""
    scene = read_scene_annotation(path, scene_key, artifact_id)
    if scene is None:
        return [], []
    return parse_scene_rules(scene)


def artifact_sidecar(directory: Path, artifact_id: str) -> Path:
    if not artifact_id or Path(artifact_id).name != artifact_id:
        raise ValueError("Invalid annotation artifact_id")
    return directory / (artifact_id + ".json")


def read_scene_annotation(path, scene_key, artifact_id):
    path = Path(path)
    collection = path.is_dir()
    if collection:
        path = artifact_sidecar(path, artifact_id)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        if collection:
            return None
        raise
    document = json.loads(raw)
    version = document["schema_version"]
    if version != 2:
        raise ValueError("Unsupported annotation schema_version")
    scenes = document["scenes"]
    if collection and any(
        scene["artifact_id"] != artifact_id for scene in scenes.values()
    ):
        raise ValueError("Annotation artifact_id does not match filename")
    key = scene_key
    if key not in scenes and "@t0=" in key:
        clip, _, _ = key.rpartition("@t0=")
        key = f"{clip}@t0=AUTO"
    if key not in scenes:
        raise KeyError(f"No annotation for {scene_key} or clip default in {path}")
    scene = scenes[key]
    if scene["artifact_id"] != artifact_id:
        raise ValueError("Annotation artifact_id does not match rollout")
    return scene


def parse_scene_rules(scene):
    controls = []
    for entry in scene["controls"]:
        entry = dict(entry)
        clock = entry.pop("signal_clock", None)
        if entry.get("signals") or clock is not None:
            if (
                entry["kind"] != "traffic_light"
                or not isinstance(clock, dict)
                or set(clock) != {"shared_clock_evidence"}
                or not isinstance(clock["shared_clock_evidence"], str)
                or not clock["shared_clock_evidence"].strip()
            ):
                raise ValueError("Signal intervals require shared clock evidence")
        controls.append(Control.from_dict(entry))
    if len({c.id for c in controls}) != len(controls):
        raise ValueError("Control ids must be unique within each scene")
    regions = []
    if scene.get("regions"):
        from eval.scenario_rules.regions import Region

        # Older v2 sidecars may mix retired lane permits with active spatial rules.
        regions = [
            Region(**entry)
            for entry in scene["regions"]
            if entry["kind"] != "permit_wrong_lane"
        ]
        ids = [r.id for r in [*controls, *regions]]
        if len(set(ids)) != len(ids):
            raise ValueError("Annotation ids must be unique within each scene")
    return controls, regions


def _signal_over_window(
    control: Control, start_us: int, end_us: int, confidence: float
) -> str:
    """Require an unambiguous state over the entire crossing uncertainty window."""
    states = set()
    cursor = start_us
    for signal in control.signals:
        if signal.end_us <= cursor:
            continue
        if signal.start_us > cursor:
            return "unknown"
        if signal.arrow is not None or signal.confidence < confidence:
            return "unknown"
        # The red lamp remains lit during the red-and-yellow preparation phase.
        states.add("red" if signal.state == "red_yellow" else signal.state)
        if signal.end_us > end_us:
            return next(iter(states)) if len(states) == 1 else "unknown"
        cursor = signal.end_us
    return "unknown"


def _classify_stop_crossing(
    crossing: int,
    crossing_fraction: float,
    distances: np.ndarray,
    speeds: np.ndarray,
    dt: np.ndarray,
    min_speed: float,
    thresholds: Thresholds,
) -> Iterator[tuple[StopOutcome | None, str, int]]:
    """Grade a stop sign only as far as the observed departure establishes."""
    travelled_m = 0.0
    deepest = 0.0
    rolled = min(min_speed, speeds[crossing - 1]) <= thresholds.rolling_speed_mps
    for i in range(crossing, len(distances)):
        if distances[i] > 0:
            break
        deepest = max(deepest, -distances[i])
        step_m = speeds[i - 1] * dt[i - 1]
        travelled_m += step_m * (1 - crossing_fraction) if i == crossing else step_m
        if speeds[i - 1] <= thresholds.stop_speed_mps:
            if deepest <= thresholds.stop_line_tolerance_m:
                yield "FULL_STOP", "stop_observed", i
                return
            if rolled:
                yield "ROLLING_STOP", "rolling_stop", i
                return
            if deepest <= thresholds.max_late_stop_distance_m:
                yield "CROSSED_WAIT_LINE", "stopped_past_line", i
                return
            yield "DID_NOT_STOP", "stopped_beyond_late_stop_distance", i
            return
        if deepest > thresholds.max_late_stop_distance_m or (
            travelled_m >= thresholds.departure_distance_m
            and deepest > thresholds.stop_line_tolerance_m
        ):
            if rolled:
                yield "ROLLING_STOP", "rolling_stop", i
            else:
                yield "DID_NOT_STOP", "no_qualifying_stop", i
            return
        if travelled_m >= thresholds.departure_distance_m:
            break

    reason = (
        "unconfirmed_line_incursion"
        if deepest <= thresholds.stop_line_tolerance_m
        else "incomplete_departure"
    )
    yield None, reason, i


def _classify_red_crossing(
    control: Control,
    crossing: int,
    crossing_fraction: float,
    timestamps: np.ndarray,
    distances: np.ndarray,
    speeds: np.ndarray,
    thresholds: Thresholds,
) -> Iterator[tuple[StopOutcome | None, str, int]]:
    """Track red entry and recheck the signal when a stopped vehicle departs."""
    held: StopOutcome | None = None
    held_at = crossing
    held_depth = 0.0
    min_speed = math.inf
    entered_on_red = False
    travelled_m = 0.0
    for i in range(crossing, len(distances)):
        dt = (timestamps[i] - timestamps[i - 1]) / 1e6
        depth = -distances[i]
        if depth < 0:
            break
        speed = speeds[i - 1]
        step_m = speed * dt
        travelled_m += step_m * (1 - crossing_fraction) if i == crossing else step_m
        past_line = depth > thresholds.stop_line_tolerance_m
        departed = held is None or (
            speed > thresholds.stop_speed_mps
            and (
                depth - held_depth > thresholds.stop_line_tolerance_m
                or travelled_m > thresholds.stop_line_tolerance_m
            )
        )
        if past_line and departed and not entered_on_red:
            phase = _signal_over_window(
                control,
                int(timestamps[i - 1]),
                int(timestamps[i]),
                thresholds.min_signal_confidence,
            )
            if phase == "green":
                if held == "CROSSED_WAIT_LINE":
                    return
                yield held, "cleared_on_green", i
                return
            if phase != "red":
                if held == "CROSSED_WAIT_LINE":
                    return
                yield None, "signal_uncertain_or_unsupported", i
                return
            entered_on_red = True
        if entered_on_red and (
            depth > thresholds.red_light_max_late_stop_distance_m
            or travelled_m >= thresholds.departure_distance_m
        ):
            if (
                min(min_speed, speed) <= thresholds.rolling_speed_mps
                and speed > thresholds.stop_speed_mps
            ):
                yield "ROLLING_STOP", "entered_on_red", i
                return
            yield "DID_NOT_STOP", "entered_on_red", i
            return
        if speed <= thresholds.stop_speed_mps:
            outcome = (
                "CROSSED_WAIT_LINE"
                if entered_on_red or held == "CROSSED_WAIT_LINE"
                else "FULL_STOP"
            )
            if held != outcome:
                held, held_at = outcome, i
                if held == "CROSSED_WAIT_LINE":
                    yield held, "entered_on_red", held_at
            # Recheck the phase if ego subsequently moves out of its stopped position.
            held_depth = depth
            travelled_m = 0.0
            entered_on_red = False
            min_speed = math.inf
        else:
            min_speed = min(min_speed, speed)
        if travelled_m >= thresholds.departure_distance_m:
            break

    if held == "CROSSED_WAIT_LINE":
        return
    if held == "FULL_STOP" and not entered_on_red:
        yield held, "stopped_at_red_line", held_at
        return
    yield None, "incomplete_departure", i


def evaluate(
    samples: list[EgoSample],
    ego_length_m: float,
    controls: list[Control],
    thresholds: Thresholds = Thresholds(),
    first_driven_timestamp_us: int | None = None,
) -> list[Event]:
    """Check directed front-bumper crossings of finite, annotated stop lines.

    Stops use interval-average ground speeds near the line. A missed stop is a violation only after observing
    the full approach from outside approach_distance_m. The crossing itself must
    intersect the finite line. Missing history and uncertain phases yield unknown.
    """
    if not math.isfinite(ego_length_m) or ego_length_m <= 0:
        raise ValueError("ego_length_m must be finite and positive")
    if len(samples) < 2:
        raise ValueError("At least two ego samples are required")
    ts = np.array([s.timestamp_us for s in samples], dtype=np.int64)
    poses = np.array([[s.x, s.y, s.z, s.yaw_rad] for s in samples], dtype=float)
    if not np.isfinite(poses).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("Ego poses must be finite and timestamps strictly increasing")
    centers = poses[:, :2]
    headings = np.column_stack([np.cos(poses[:, 3]), np.sin(poses[:, 3])])
    front = centers + headings * (ego_length_m / 2)
    dt = np.diff(ts) / 1e6
    speeds = np.linalg.norm(np.diff(centers, axis=0), axis=1) / dt
    events = []
    for control in controls:
        a, b = np.array(control.line_xy, dtype=float)
        tangent = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-tangent[1], tangent[0]])
        approach = np.array(
            [
                math.cos(control.approach_heading_rad),
                math.sin(control.approach_heading_rad),
            ]
        )
        normal *= 1 if normal @ approach > 0 else -1
        distances = (a - front) @ normal
        lateral = (front - a) @ tangent
        near = (
            (distances >= 0)
            & (distances <= thresholds.approach_distance_m)
            & (headings @ approach >= math.cos(math.pi / 4))
            & (
                np.abs(poses[:, 2] - control.elevation_m)
                <= thresholds.max_elevation_delta_m
            )
        )
        within_line = (lateral >= 0) & (lateral <= np.linalg.norm(b - a))
        full_approach = False
        min_approach_speed = math.inf
        stopped_s = max_stopped_s = 0.0
        for i in range(1, len(samples)):
            if not near[i - 1] and not near[i]:
                full_approach = False
                min_approach_speed = math.inf
                stopped_s = max_stopped_s = 0.0
            if near[i] and distances[i - 1] > thresholds.approach_distance_m:
                full_approach = True
            in_stop_zone = (
                near[i - 1]
                and near[i]
                and within_line[i - 1]
                and within_line[i]
                and max(distances[i - 1], distances[i]) <= thresholds.stop_distance_m
            )
            if in_stop_zone:
                min_approach_speed = min(min_approach_speed, speeds[i - 1])
            if in_stop_zone and speeds[i - 1] <= thresholds.stop_speed_mps:
                stopped_s += dt[i - 1]
                max_stopped_s = max(max_stopped_s, stopped_s)
            else:
                stopped_s = 0.0
            if not (distances[i - 1] > 0 >= distances[i]):
                continue
            fraction = distances[i - 1] / (distances[i - 1] - distances[i])
            crossing_lateral = lateral[i - 1] + fraction * (lateral[i] - lateral[i - 1])
            if not 0 <= crossing_lateral <= np.linalg.norm(b - a):
                continue
            crossing_z = poses[i - 1, 2] + fraction * (poses[i, 2] - poses[i - 1, 2])
            if abs(crossing_z - control.elevation_m) > thresholds.max_elevation_delta_m:
                continue
            if min(headings[i - 1] @ approach, headings[i] @ approach) < math.cos(
                math.pi / 4
            ):
                continue
            crossing_ts = int(round(int(ts[i - 1]) + fraction * int(ts[i] - ts[i - 1])))
            if (
                first_driven_timestamp_us is not None
                and ts[i - 1] < first_driven_timestamp_us
            ):
                continue
            state = None
            outcome = None
            light_outcome = None
            decision = i
            earlier = []
            if control.kind == "entry_prohibition":
                if any(
                    h.start_us <= ts[i - 1] and ts[i] < h.end_us
                    for h in control.hold_intervals
                ):
                    status, reason = "violation", "entered_during_hold"
                else:
                    status, reason = "unknown", "no_confirmed_hold_over_crossing"
            elif control.kind == "traffic_light":
                state = _signal_over_window(
                    control,
                    int(ts[i - 1]),
                    int(ts[i]),
                    thresholds.min_signal_confidence,
                )
                if state == "red":
                    *earlier, (light_outcome, reason, decision) = (
                        _classify_red_crossing(
                            control, i, fraction, ts, distances, speeds, thresholds
                        )
                    )
                    if light_outcome == "FULL_STOP" or reason == "cleared_on_green":
                        status = "pass"
                    elif light_outcome is None:
                        status = "unknown"
                    elif min_approach_speed <= thresholds.stop_speed_mps:
                        status, reason = "unknown", "turn_on_red_permission_unobserved"
                        light_outcome, earlier = None, []
                    elif not full_approach:
                        status, reason = "unknown", "incomplete_approach_history"
                        light_outcome, earlier = None, []
                    else:
                        status = "violation"
                else:
                    status = {"green": "pass"}.get(state, "unknown")
                    reason = {"green": "entered_on_green"}.get(
                        state, "signal_uncertain_or_unsupported"
                    )
            elif min_approach_speed <= thresholds.stop_speed_mps:
                outcome = "FULL_STOP"
                status, reason = "pass", "stop_observed"
            else:
                *earlier, (outcome, reason, decision) = _classify_stop_crossing(
                    i,
                    fraction,
                    distances,
                    speeds,
                    dt,
                    min_approach_speed,
                    thresholds,
                )
                if not full_approach and outcome != "FULL_STOP":
                    outcome, reason = None, "incomplete_approach_history"
                    earlier = []
                status = (
                    "unknown"
                    if outcome is None
                    else ("pass" if outcome == "FULL_STOP" else "violation")
                )
            events.append(
                Event(
                    control.id,
                    control.kind,
                    crossing_ts,
                    status,
                    reason,
                    control.source,
                    (int(ts[i - 1]), int(ts[i])),
                    max_stopped_s,
                    int(ts[decision]),
                    state,
                    outcome,
                    light_outcome,
                    tuple(
                        PenaltyObservation(int(ts[j]), grade)
                        for grade, _, j in earlier
                        if grade is not None
                    ),
                )
            )
            full_approach = False
            min_approach_speed = math.inf
            stopped_s = max_stopped_s = 0.0
    return sorted(events, key=lambda event: (event.timestamp_us, event.control_id))


def make_report(
    events: list[Event], controls: list[Control], thresholds: Thresholds
) -> dict:
    """Keep unknown coverage separate from pass/violation counts."""
    counts = {
        status: sum(e.status == status for e in events)
        for status in ("pass", "violation", "unknown")
    }
    return {
        "schema_version": 1,
        "thresholds": asdict(thresholds),
        "annotated_controls": len(controls),
        "crossings": len(events),
        "counts": counts,
        "evaluated_fraction": (
            (counts["pass"] + counts["violation"]) / len(events) if events else None
        ),
        "events": [asdict(e) for e in events],
        "scope": "Annotated directed line crossings only; no crossings is not a compliance pass.",
    }
