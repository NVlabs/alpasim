# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import gzip
import json
import pickle
from dataclasses import replace

import numpy as np
import pytest
from alpasim_grpc.v0.logging_pb2 import LogEntry, RolloutMetadata
from alpasim_utils import logs
from alpasim_utils.geometry import Pose, Trajectory
from test_asl_loader import _create_actor_poses, _create_rollout_metadata

from eval.accumulator import EvalDataAccumulator
from eval.asl_loader import load_scenario_eval_input_from_asl
from eval.data import AggregationType, MetricReturn, ScenarioEvalInput, SimulationResult
from eval.online_map import OnlineMap, SelectionReason
from eval.scenario_evaluator import ScenarioEvaluator
from eval.schema import OnlineMapConfig
from eval.scorers.offroad import OffRoadScorer


def write_map(tmp_path, positions=None, times=None):
    positions = positions or [[0, 0, 0], [10, 0, 0]]
    times = times or [1_000_000, 2_000_000]
    snapshots = []
    for t, p in zip(times, positions, strict=True):
        x, y, z = p
        snapshots.append(
            {
                "timestamp_us": t,
                "rig_position_local": p,
                "lanes": [
                    {
                        "center": [[x - 8, y, z], [x + 8, y, z]],
                        "left": [[x - 8, y + 2, z], [x + 8, y + 2, z]],
                        "right": [[x - 8, y - 2, z], [x + 8, y - 2, z]],
                    }
                ],
                "road_edges": [[[x - 8, y - 2, z], [x + 8, y - 2, z]]],
            }
        )
    payload = {
        "schema_version": 1,
        "coordinate_frame": "local",
        "artifact_uuid": "artifact",
        "scene_id": "clipgt-clip",
        "valid_time_range_us": [times[0], times[-1]],
        "provenance": {"source": "test"},
        "snapshots": snapshots,
    }
    path = tmp_path / "artifact.online_map.json.gz"
    with gzip.open(path, "wt") as stream:
        json.dump(payload, stream)
    return path


def test_spatial_selection_and_pickle(tmp_path):
    maps = OnlineMap.load(write_map(tmp_path), "artifact", "clipgt-clip")
    maps = pickle.loads(pickle.dumps(maps))
    # At the first timestamp, the simulated ego has advanced to the second snapshot.
    result = maps.select_snapshot(
        np.array([10, 0, 0]), 1_000_000, None, OnlineMapConfig()
    )
    assert result.index == 1
    assert result.reason == SelectionReason.SELECTED
    assert len(maps.vector_map(1).get_current_lane(np.array([10, 0, 0, 0]))) == 1


def test_unknown_outside_distance_height_and_time(tmp_path):
    maps = OnlineMap.load(write_map(tmp_path), "artifact", "clipgt-clip")
    cfg = OnlineMapConfig()
    assert (
        maps.select_snapshot(np.array([100, 0, 0]), 1_000_000, None, cfg).reason
        == SelectionReason.DISTANCE
    )
    assert (
        maps.select_snapshot(np.array([0, 0, 10]), 1_000_000, None, cfg).reason
        == SelectionReason.ELEVATION
    )
    assert (
        maps.select_snapshot(np.array([0, 0, 0]), 0, None, cfg).reason
        == SelectionReason.TIME
    )


def test_revisit_is_ambiguous_without_continuity(tmp_path):
    maps = OnlineMap.load(
        write_map(tmp_path, [[0, 0, 0], [0, 0, 0]], [1_000_000, 20_000_000]),
        "artifact",
        "clipgt-clip",
    )
    assert (
        maps.select_snapshot(np.zeros(3), 1_000_000, None, OnlineMapConfig()).reason
        == SelectionReason.AMBIGUOUS
    )
    assert (
        maps.select_snapshot(np.zeros(3), 20_000_000, 1, OnlineMapConfig()).index == 1
    )


def test_stacked_roads_use_height(tmp_path):
    maps = OnlineMap.load(
        write_map(tmp_path, [[0, 0, 0], [0, 0, 10]]), "artifact", "clipgt-clip"
    )
    assert (
        maps.select_snapshot(
            np.array([0, 0, 10]), 1_000_000, None, OnlineMapConfig()
        ).index
        == 1
    )


def test_identity_mismatch_rejected(tmp_path):
    with pytest.raises(ValueError, match="identity"):
        OnlineMap.load(write_map(tmp_path), "different-artifact", "clipgt-clip")


def test_wrong_direction_is_not_masked_by_selector(tmp_path):
    maps = OnlineMap.load(write_map(tmp_path), "artifact", "clipgt-clip")
    # Selection intentionally uses position, not the simulated heading, so wrong-way
    # driving cannot evade evaluation by failing a heading filter.
    assert (
        maps.select_snapshot(np.zeros(3), 1_000_000, None, OnlineMapConfig()).index == 0
    )


def scenario(y=0):
    times = np.array([1_000_000, 2_000_000], dtype=np.uint64)
    # EGO trajectories are AABB centers; snapshot lookup must undo this offset.
    offset = Pose(
        np.array([1.5, 0, 0], dtype=np.float32),
        np.array([0, 0, 0, 1], dtype=np.float32),
    )
    positions = np.array([[1.5, y, 0], [11.5, y, 0]], dtype=np.float32)
    trajectory = Trajectory(
        times, positions, np.array([[0, 0, 0, 1]] * 2, dtype=np.float32)
    )
    metadata = RolloutMetadata.SessionMetadata(
        session_uuid="test",
        scene={"source": {"clip": {"clip_id": "clip", "usdz_uuid": "artifact"}}},
    )
    return ScenarioEvalInput(
        session_metadata=metadata,
        run_uuid="run",
        run_name="test",
        ego_coords_rig_to_aabb_center=offset,
        ego_aabb_x_m=4,
        ego_aabb_y_m=2,
        ego_aabb_z_m=1.5,
        actor_trajectories={"EGO": (trajectory, (4, 2, 1.5))},
        ego_recorded_ground_truth_trajectory=trajectory,
    )


@pytest.mark.parametrize(
    "y,expected,valid", [(0, 0, True), (-2, 1, True), (4, 0, True)]
)
def test_real_scorer_containment_contact_and_no_contact(
    tmp_path, default_eval_config, y, expected, valid
):
    write_map(tmp_path)
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(scenario(y), default_eval_config)
    metrics = {m.name: m for m in OffRoadScorer(default_eval_config).calculate(sim)}
    assert metrics["offroad"].valid == [valid, valid]
    if valid:
        assert metrics["offroad"].values == [expected, expected]
    else:
        assert np.isnan(metrics["offroad"].aggregate())
        assert (
            metrics["online_map_selection_reason"].values
            == [SelectionReason.UNOBSERVED] * 2
        )
    if y == 0:
        assert metrics["online_map_snapshot_distance_m"].values == [0, 0]


def test_scene_without_sidecar_keeps_static_map(tmp_path, default_eval_config):
    static = OnlineMap.load(write_map(tmp_path), "artifact", "clipgt-clip").vector_map(
        0
    )
    inputs = scenario()
    inputs.vec_map = static
    default_eval_config.online_map.directory = str(tmp_path / "missing")
    assert (
        SimulationResult.from_scenario_input(inputs, default_eval_config).online_map
        is None
    )


def test_sidecar_replaces_static_map_for_offroad(tmp_path, default_eval_config):
    """A static map on which the ego touches the road edge does not override the sidecar."""
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    # One 16 m snapshot lane covering both ego samples, with its right edge under the ego.
    shifted = write_map(static_dir, positions=[[5, 2, 0], [15, 2, 0]])
    write_map(tmp_path)
    inputs = scenario()
    inputs.vec_map = OnlineMap.load(shifted, "artifact", "clipgt-clip").vector_map(0)
    assert OffRoadScorer(default_eval_config).calculate(
        SimulationResult.from_scenario_input(inputs, default_eval_config)
    )[0].values == [1.0, 1.0]
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(inputs, default_eval_config)
    metrics = {m.name: m for m in OffRoadScorer(default_eval_config).calculate(sim)}
    assert metrics["offroad"].values == [0.0, 0.0]
    assert metrics["offroad"].valid == [True, True]


def test_enabled_missing_sidecar_fails_before_scorers(tmp_path, default_eval_config):
    default_eval_config.online_map.directory = str(tmp_path)
    with pytest.raises(FileNotFoundError):
        SimulationResult.from_scenario_input(scenario(), default_eval_config)


def test_online_map_is_on_only_with_a_directory(tmp_path, default_eval_config):
    """Without ``eval.online_map.directory`` no sidecar is loaded and offroad is optional."""
    write_map(tmp_path)
    result = SimulationResult.from_scenario_input(scenario(), default_eval_config)
    assert result.online_map is None
    assert not OffRoadScorer(default_eval_config).required
    default_eval_config.online_map.directory = str(tmp_path)
    result = SimulationResult.from_scenario_input(scenario(), default_eval_config)
    assert result.online_map is not None
    assert OffRoadScorer(default_eval_config).required


def test_unknown_steps_cannot_pass_but_keep_an_observed_event():
    metric = MetricReturn(
        name="event",
        invalid_is_unknown=True,
        timestamps_us=[0, 1],
        values=[0.0, float("nan")],
        valid=[True, False],
        time_aggregation=AggregationType.MAX,
    )
    assert np.isnan(metric.aggregate())
    metric.values[0] = 1.0
    assert metric.aggregate() == 1.0


def test_missing_offroad_output_fails_evaluation(
    tmp_path, default_eval_config, monkeypatch
):
    write_map(tmp_path)
    default_eval_config.online_map.directory = str(tmp_path)
    evaluator = ScenarioEvaluator(default_eval_config)

    def fail_scorer(self, sim):
        raise RuntimeError("offroad scoring failed")

    monkeypatch.setattr(OffRoadScorer, "calculate", fail_scorer)
    with pytest.raises(RuntimeError, match="offroad scoring failed"):
        evaluator.evaluate(scenario())


@pytest.mark.asyncio
async def test_runtime_memory_and_asl_have_same_online_scores(
    tmp_path, default_eval_config
):
    write_map(tmp_path, [[0, 0, 0], [9, 0, 0]], [0, 900_000])
    default_eval_config.online_map.directory = str(tmp_path)
    metadata = _create_rollout_metadata()
    metadata.session_metadata.scene.source.clip.clip_id = "clip"
    metadata.session_metadata.scene.source.clip.usdz_uuid = "artifact"
    messages = [LogEntry(rollout_metadata=metadata)] + [
        LogEntry(actor_poses=_create_actor_poses(i * 100_000, float(i)))
        for i in range(10)
    ]
    accumulator = EvalDataAccumulator(default_eval_config)
    path = tmp_path / "rollout.asl"
    async with logs.LogWriter(path) as writer:
        for message in messages:
            accumulator.handle_message(message)
            await writer.on_message(message)
    runtime_input = accumulator.build_scenario_eval_input(
        run_uuid="run", run_name="test", vec_map=None
    )
    offline_input = await load_scenario_eval_input_from_asl(
        str(path), default_eval_config, {}, {"run_uuid": "run", "run_name": "test"}
    )
    outputs = []
    for inputs in (runtime_input, offline_input):
        sim = SimulationResult.from_scenario_input(inputs, default_eval_config)
        outputs.append(
            {
                m.name: (m.values, m.valid)
                for m in OffRoadScorer(default_eval_config).calculate(sim)
            }
        )
    assert outputs[0] == outputs[1]
    assert outputs[0]["offroad"] == ([0.0] * 10, [True] * 10)


@pytest.mark.parametrize("corrupt_timestamp", [False, True])
def test_video_uses_scored_snapshot_and_clears_map_on_unknown(
    tmp_path, default_eval_config, corrupt_timestamp
):
    import io

    import matplotlib.pyplot as plt
    from PIL import Image

    from eval.aggregation.processing import UnprocessedMetricsDFs
    from eval.data import Camera, create_metrics_dataframe
    from eval.video import create_video_animation

    static_dir = tmp_path / "static"
    static_dir.mkdir()
    # A static map 10 m beside the ego; the video must never draw it next to the sidecar.
    static_map = OnlineMap.load(
        write_map(static_dir, positions=[[0, 10, 0], [10, 10, 0]]),
        "artifact",
        "clipgt-clip",
    ).vector_map(0)
    write_map(tmp_path)
    cfg = default_eval_config
    cfg.online_map.directory = str(tmp_path)
    cfg.video.camera_id_to_render = "test"
    inputs = scenario()
    inputs.vec_map = static_map
    sim = SimulationResult.from_scenario_input(inputs, cfg)
    png = io.BytesIO()
    Image.new("RGB", (32, 24)).save(png, format="PNG")
    sim.cameras.camera_by_logical_id["test"] = Camera(
        "test", [1_000_000, 2_000_000], [png.getvalue()] * 2
    )
    metrics = OffRoadScorer(cfg).calculate(sim)
    by_name = {m.name: m for m in metrics}
    # Recorded diagnostics are authoritative even when they differ from what a
    # fresh selection from this frame's position would produce.
    by_name["online_map_snapshot_timestamp_us"].values[:] = [2_000_000, float("nan")]
    by_name["online_map_coverage"].values[:] = [1.0, 0.0]
    by_name["online_map_selection_reason"].values[:] = [
        0.0,
        float(SelectionReason.DISTANCE),
    ]
    if corrupt_timestamp:
        by_name["online_map_snapshot_timestamp_us"].values[0] += 1
    frame = create_metrics_dataframe(metrics, "clip", "test", "run", "test")
    if corrupt_timestamp:
        with pytest.raises(ValueError, match="Unknown online-map snapshot timestamp"):
            create_video_animation(UnprocessedMetricsDFs(frame), sim, cfg)
        plt.close("all")
        return
    animation, _ = create_video_animation(UnprocessedMetricsDFs(frame), sim, cfg)
    artists = animation._func(1_000_000)
    labels = [a.get_text() for a in artists if hasattr(a, "get_text")]
    assert any("Snapshot: 2000000" in label and "OBSERVED" in label for label in labels)
    map_lines = [a for a in artists if hasattr(a, "get_color") and a.get_color() == "b"]
    assert map_lines
    assert min(map_lines[0].get_xdata()) == 2.0
    artists = animation._func(2_000_000)
    assert all(line.axes is None for line in map_lines)
    labels = [a.get_text() for a in artists if hasattr(a, "get_text")]
    assert any(
        "UNKNOWN (DISTANCE)" in label and "Snapshot: none" in label for label in labels
    )
    assert not [a for a in artists if hasattr(a, "get_color") and a.get_color() == "b"]
    plt.close(animation._fig)

    # An uncovered first frame draws no map either, not the scene's static map.
    by_name["online_map_snapshot_timestamp_us"].values[:] = [float("nan"), 2_000_000]
    by_name["online_map_coverage"].values[:] = [0.0, 1.0]
    by_name["online_map_selection_reason"].values[:] = [
        float(SelectionReason.DISTANCE),
        0.0,
    ]
    frame = create_metrics_dataframe(metrics, "clip", "test", "run", "test")
    animation, _ = create_video_animation(UnprocessedMetricsDFs(frame), sim, cfg)
    artists = animation._func(1_000_000)
    assert not [a for a in artists if hasattr(a, "get_color") and a.get_color() == "b"]
    plt.close(animation._fig)


def test_colocated_map_resolution_and_ambiguous_layout(tmp_path, default_eval_config):
    path = write_map(tmp_path)
    folder = tmp_path / "clipgt-clip"
    folder.mkdir()
    path.rename(folder / path.name)
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(scenario(), default_eval_config)
    assert sim.online_map is not None
    write_map(tmp_path)
    with pytest.raises(ValueError, match="Ambiguous online map"):
        SimulationResult.from_scenario_input(scenario(), default_eval_config)


@pytest.mark.parametrize("y", [0, -2, 4])
def test_online_uses_static_offroad_semantics(tmp_path, default_eval_config, y):
    write_map(tmp_path)
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(scenario(y), default_eval_config)
    online = OffRoadScorer(default_eval_config).calculate(sim)[0]
    expected = []
    for index in range(2):
        static = replace(sim, online_map=None, vec_map=sim.online_map.vector_map(index))
        result = OffRoadScorer(default_eval_config).calculate(static)[0]
        expected.append(result.values[index])
    assert online.values == expected
    assert all(online.valid)


@pytest.mark.parametrize("empty", [False, True])
def test_later_snapshot_without_road_edges(tmp_path, default_eval_config, empty):
    path = write_map(tmp_path)
    with gzip.open(path, "rt") as stream:
        payload = json.load(stream)
    payload["snapshots"][1]["road_edges"] = []
    if empty:
        payload["snapshots"][1]["lanes"] = []
    with gzip.open(path, "wt") as stream:
        json.dump(payload, stream)
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(scenario(), default_eval_config)
    metrics = {m.name: m for m in OffRoadScorer(default_eval_config).calculate(sim)}
    assert metrics["offroad"].valid == [True, not empty]
    assert metrics["offroad"].values[0] == 0.0
    if empty:
        assert np.isnan(metrics["offroad"].values[1])
        # An unobserved pose leaves the rollout's offroad outcome unknown.
        assert np.isnan(metrics["offroad"].aggregate())
        assert (
            metrics["online_map_selection_reason"].values[1]
            == SelectionReason.UNOBSERVED
        )
    else:
        assert metrics["offroad"].values[1] == 0.0
        assert (
            metrics["online_map_selection_reason"].values[1] == SelectionReason.SELECTED
        )


@pytest.mark.parametrize("y,expected", [(0, 0.0), (-2, 1.0)])
def test_road_edge_only_snapshot(tmp_path, default_eval_config, y, expected):
    path = write_map(tmp_path)
    with gzip.open(path, "rt") as stream:
        payload = json.load(stream)
    for snapshot in payload["snapshots"]:
        snapshot["lanes"] = []
    with gzip.open(path, "wt") as stream:
        json.dump(payload, stream)
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(scenario(y), default_eval_config)
    metrics = {m.name: m for m in OffRoadScorer(default_eval_config).calculate(sim)}
    assert metrics["offroad"].values == [expected, expected]
    assert metrics["offroad"].valid == [True, True]
    assert metrics["wrong_lane"].valid == [False, False]
    assert metrics["min_distance_to_lane_boundary_m"].valid == [False, False]


def test_online_lane_metrics_match_static(tmp_path, default_eval_config):
    write_map(tmp_path)
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(scenario(), default_eval_config)
    scorer = OffRoadScorer(default_eval_config)
    online = {m.name: m for m in scorer.calculate(sim)}
    for index in range(2):
        static = scorer.calculate(
            replace(sim, online_map=None, vec_map=sim.online_map.vector_map(index))
        )
        for metric in static:
            assert online[metric.name].valid[index]
            assert online[metric.name].values[index] == pytest.approx(
                metric.values[index]
            )


def test_sidecar_is_shared_between_rollouts(tmp_path, default_eval_config, monkeypatch):
    write_map(tmp_path)
    default_eval_config.online_map.directory = str(tmp_path)
    first = SimulationResult.from_scenario_input(scenario(), default_eval_config)

    def unexpected_read(*args, **kwargs):
        pytest.fail("Sidecar was read again for the same artifact")

    monkeypatch.setattr(gzip, "open", unexpected_read)
    second = SimulationResult.from_scenario_input(scenario(-2), default_eval_config)
    assert first.online_map is second.online_map


def test_empty_static_map_uses_online_fallback(tmp_path, default_eval_config):
    """An empty static map must not hide an available online sidecar."""
    from trajdata.maps import VectorMap

    write_map(tmp_path)
    inputs = scenario()
    inputs.vec_map = VectorMap(map_id="test:empty")
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(inputs, default_eval_config)
    assert sim.online_map is not None
    metrics = {m.name: m for m in OffRoadScorer(default_eval_config).calculate(sim)}
    assert metrics["offroad"].valid == [True, True]


def test_unobserved_snapshot_preserves_revisit_anchor(tmp_path, default_eval_config):
    """An empty first snapshot must retain continuity into a later repeated visit."""
    path = write_map(
        tmp_path,
        positions=[[0, 0, 0], [10, 0, 0], [10, 0, 0]],
        times=[1_000_000, 2_000_000, 6_000_000],
    )
    with gzip.open(path, "rt") as stream:
        payload = json.load(stream)
    payload["snapshots"][0]["lanes"] = []
    payload["snapshots"][0]["road_edges"] = []
    with gzip.open(path, "wt") as stream:
        json.dump(payload, stream)
    default_eval_config.online_map.directory = str(tmp_path)
    sim = SimulationResult.from_scenario_input(scenario(), default_eval_config)
    metrics = {m.name: m for m in OffRoadScorer(default_eval_config).calculate(sim)}
    assert metrics["offroad"].valid == [False, True]
    assert metrics["online_map_selection_reason"].values == [
        SelectionReason.UNOBSERVED,
        SelectionReason.SELECTED,
    ]
