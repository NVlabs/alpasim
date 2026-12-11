# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation
import json
import math

import pytest

from eval.scenario_rules.core import EgoSample, load_annotations
from eval.scenario_rules.regions import Region, classify_regions, summarize_keep_out


def test_only_active_keep_outs_count_positive_footprint_overlap():
    polygon = [[2, -1], [4, -1], [4, 1], [2, 1]]
    closure = Region("cones", "keep_out", polygon, 0, "test", start_us=10, end_us=60)
    passage = Region("road", "drivable_area", polygon, 0, "test")
    samples = [
        EgoSample(t, x, 0, z, 0)
        for t, x, z in [(5, 1, 0), (10, 0, 0), (20, 1, 0), (50, 1, 4), (60, 1, 0)]
    ]
    rows = classify_regions(samples, 4, 2, [passage, closure], 10, 2)
    assert [(r["timestamp_us"], r["keep_out_overlap_m2"]) for r in rows] == [
        (10, {}),  # touching the edge
        (20, {"cones": 2}),
        (50, {}),  # above the closure
        (60, {}),  # closure has expired
    ]


def test_keep_out_duration_counts_adjacent_overlaps_at_half_second_cadence():
    rows = [
        {"timestamp_us": i * 500_000, "keep_out_overlap_m2": overlap}
        for i, overlap in enumerate([{"cones": 1}, {"cones": 2}, {}, {"cones": 1}])
    ]
    assert summarize_keep_out(rows)["cones"]["bracketed_duration_s"] == 0.5


def test_signal_intervals_require_a_shared_source_clock(tmp_path):
    control = dict(
        id="signal",
        kind="traffic_light",
        line_xy=[[0, -2], [0, 2]],
        elevation_m=0,
        approach_heading_rad=0,
        source="test",
        signals=[dict(start_us=10, end_us=20, state="red", confidence=1)],
    )
    scene = dict(artifact_id="a", controls=[control])
    path = tmp_path / "sidecar.json"

    def save():
        path.write_text(json.dumps(dict(schema_version=2, scenes={"s": scene})))

    save()
    with pytest.raises(ValueError, match="clock"):
        load_annotations(path, "s", "a")
    path.write_text(json.dumps(dict(schema_version=1, scenes={"s": scene})))
    with pytest.raises(ValueError, match="schema_version"):
        load_annotations(path, "s", "a")
    control["signal_clock"] = {"rollout_id": "r"}
    save()
    with pytest.raises(ValueError, match="clock"):
        load_annotations(path, "s", "a")
    control["signal_clock"] = {"shared_clock_evidence": "recorded clip timestamps"}
    save()
    assert load_annotations(path, "s", "a")[0][0].signals[0].state == "red"
    with pytest.raises(ValueError, match="artifact_id"):
        load_annotations(path, "s", "some-other-artifact")


def test_invalid_regions_fail_before_scoring():
    with pytest.raises(ValueError, match="polygon"):
        Region("bad", "keep_out", [[0, 0], [1, 1], [0, 1], [1, 0]], 0, "test")
    with pytest.raises(ValueError, match="Unknown region kind"):
        Region("bad", "unknown", [[0, 0], [1, 0], [0, 1]], 0, "test")


def test_drivable_area_preserves_lane_diagnostics_and_keep_out_overlap(
    tmp_path, default_eval_config, monkeypatch
):
    from types import SimpleNamespace

    import numpy as np
    from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
    from alpasim_utils.geometry import Pose, Trajectory
    from shapely.geometry import box

    from eval.data import RAABB, RenderableTrajectory
    from eval.scorers import offroad
    from eval.scorers.scenario_rules import ScenarioRulesScorer

    config = default_eval_config
    config.vehicle.vehicle_shrink_factor = 0.5
    stamps = np.array([0, 100_000, 200_000], dtype=np.uint64)
    traj = RenderableTrajectory.from_trajectory(
        Trajectory.from_poses(
            stamps,
            [
                Pose(
                    position=np.array([x, 0, 0], dtype=float),
                    quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
                )
                for x in [-1, 0, 2]
            ],
        ),
        RAABB(2, 1, 1, 0),
    )
    result = SimpleNamespace(
        session_metadata=RolloutMetadata.SessionMetadata(
            scene={"source": {"clip": {"clip_id": "clip", "usdz_uuid": "a"}}}
        ),
        online_map=None,
        vec_map=SimpleNamespace(lanes=["lane"]),
        actor_polygons=None,
        actor_trajectories={"EGO": traj},
        timestamps_us=stamps,
        first_driven_timestamp_us=100_000,
    )
    polygon = [[-3, -2], [3, -2], [3, 2], [-3, 2]]
    path = tmp_path / "zones.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scenes": {
                    "clip@t0=AUTO": {
                        "artifact_id": "a",
                        "controls": [],
                        "regions": [
                            dict(
                                id="road",
                                kind="drivable_area",
                                source="test",
                                elevation_m=0,
                                polygon_xy=polygon,
                            ),
                            dict(
                                id="cones",
                                kind="keep_out",
                                source="test",
                                elevation_m=0,
                                polygon_xy=polygon,
                            ),
                        ],
                    }
                },
            }
        )
    )
    config.scorers.scenario_rules.annotations_path = str(path)
    monkeypatch.setattr(
        offroad,
        "_compute_off_lane",
        lambda *a, **kw: dict(
            ego_xyzh=np.zeros(4),
            ego_polygon=box(-1, -1, 1, 1),
            possible_current_lanes=[],
            curr_lanes_containing_polygon=[True],
            rel_ego_yaw_to_center_line=[math.pi],
        ),
    )
    metrics = {m.name: m for m in offroad.OffRoadScorer(config).calculate(result)}
    assert metrics["wrong_lane"].values == [True, True, True]
    areas = next(
        m
        for m in ScenarioRulesScorer(config).calculate(result)
        if m.name.endswith("overlap_m2")
    )
    assert areas.values == [8, 6]

    result.vec_map.lanes.clear()
    metrics = {m.name: m for m in offroad.OffRoadScorer(config).calculate(result)}
    assert metrics["wrong_lane"].valid == [False, False, False]
    assert np.isnan(metrics["wrong_lane"].values).all()

    path.write_text('{"schema_version": 2, "scenes": {}}')
    metrics = {m.name for m in offroad.OffRoadScorer(config).calculate(result)}
    assert {"offroad", "wrong_lane", "min_distance_to_lane_boundary_m"} <= metrics
    from eval.scorers.base import ScorerGroup

    with pytest.raises(KeyError, match="clip@t0=AUTO"):
        ScorerGroup([ScenarioRulesScorer(config)]).calculate(result)


def test_sidecar_collection_skips_unannotated_rollouts_and_checks_identity(
    tmp_path, default_eval_config
):
    from types import SimpleNamespace

    from alpasim_grpc.v0.logging_pb2 import RolloutMetadata

    from eval.scenario_rules.core import load_annotations
    from eval.scorers.scenario_rules import ScenarioRulesScorer

    default_eval_config.scorers.scenario_rules.annotations_path = str(tmp_path)
    scorer = ScenarioRulesScorer(default_eval_config)
    rollout = SimpleNamespace(
        session_metadata=RolloutMetadata.SessionMetadata(
            scene={"source": {"clip": {"clip_id": "clip", "usdz_uuid": "pin"}}}
        )
    )
    assert scorer.calculate(rollout) == []
    path = tmp_path / "pin.json"
    sidecar = {
        "schema_version": 2,
        "scenes": {"clip@t0=123": {"artifact_id": "pin", "controls": []}},
    }
    path.write_text(json.dumps(sidecar))
    with pytest.raises(KeyError, match="clip@t0=AUTO"):
        scorer.calculate(rollout)
    default = {
        "artifact_id": "pin",
        "controls": [],
        "regions": [
            dict(
                id="cones",
                kind="keep_out",
                polygon_xy=[[0, 0], [1, 0], [0, 1]],
                source="test",
                elevation_m=0,
            )
        ],
    }
    sidecar["scenes"]["clip@t0=AUTO"] = default
    path.write_text(json.dumps(sidecar))
    assert load_annotations(tmp_path, "clip@t0=123", "pin") == ([], [])
    assert load_annotations(tmp_path, "clip@t0=456", "pin")[1][0].id == "cones"
    with pytest.raises(KeyError, match="another-clip"):
        load_annotations(tmp_path, "another-clip@t0=456", "pin")
    sidecar["scenes"]["clip@t0=123"]["artifact_id"] = "other"
    path.write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match="artifact_id"):
        load_annotations(tmp_path, "clip@t0=AUTO", "pin")
