# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation
"""Replay synthetic public fixtures and, when supplied, locally downloaded public drives."""

import csv
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from eval.scenario_rules.__main__ import score
from eval.scenario_rules.core import Thresholds

DATA = Path(__file__).resolve().parents[3] / "data"
ANNOTATIONS = DATA / "scenario_rules/annotations"
FIXTURES = Path(__file__).parent / "data/scenario_rules"


@pytest.fixture(scope="module")
def public_catalog():
    with (DATA / "scenes/clip_catalog.csv").open() as stream:
        return {r["uuid"]: r for r in csv.DictReader(stream)}


@pytest.mark.parametrize(
    "case,expected",
    [
        ("stop-and-proceed", [("pass", "stop_observed", 1574019100000)]),
        ("missed-stop", [("violation", "no_qualifying_stop", 1574019100000)]),
        ("short-approach", [("unknown", "incomplete_approach_history", 1574019100000)]),
        ("stay-before-line", []),
        # The recorded approach begins only 2.5 m upstream of this red crossing.
        ("red-crossing", [("unknown", "incomplete_approach_history", 5846000000)]),
        ("green-crossing", [("pass", "entered_on_green", 5849000000)]),
        ("phase-gap", [("unknown", "signal_uncertain_or_unsupported", 5846700000)]),
    ],
)
def test_public_replay(case, expected, public_catalog):
    bundle = json.loads((FIXTURES / f"{case}.json").read_bytes())
    row = public_catalog[bundle["artifact_id"]]
    assert bundle["scene_key"] == row["clip_id"] + "@t0=AUTO"
    report = score(bundle, ANNOTATIONS, Thresholds())
    assert report["annotated_controls"] > 0
    assert [
        (e["status"], e["reason"], e["timestamp_us"]) for e in report["events"]
    ] == expected


@pytest.mark.skipif(
    "ALPASIM_PUBLIC_USDZ_DIR" not in os.environ,
    reason="Requires locally downloaded public NuRec USDZs",
)
@pytest.mark.parametrize(
    "pin,expected",
    [
        ("4bffde5f-0e7d-4c9e-9d39-f4205361c854", ["stop_observed"]),
        ("25b34091-4266-4a46-8e88-9653011daeea", ["rolling_stop"]),
        ("4a3a3a9e-18db-49c2-9bf6-b99dd1e9e69f", ["stop_observed"]),
        ("1b674b06-f98a-427b-a4ea-0271254407b0", []),
        ("cdd5330b-5bb9-4543-a866-70e775a6c999", ["entered_on_green"]),
        ("0e0cd505-8bcf-4391-81bf-f80a7191e9f8", ["entered_on_green"]),
    ],
)
def test_public_recorded_drive(pin, expected, public_catalog):
    row = public_catalog[pin]
    with zipfile.ZipFile(
        Path(os.environ["ALPASIM_PUBLIC_USDZ_DIR"]) / row["path"]
    ) as archive:
        metadata = yaml.safe_load(archive.read("metadata.yaml"))
        assert (metadata["uuid"], metadata["scene_id"]) == (pin, row["clip_id"])
        rigs = json.loads(archive.read("rig_trajectories.json"))["rig_trajectories"]
    (rig,) = [r for r in rigs if r["sequence_id"] == row["clip_id"]]
    poses = np.asarray(rig["T_rig_worlds"])
    box = rig["rig_bbox"]
    assert np.allclose(box["rot"], 0)
    # ASL ego poses refer to the bounding-box center. NuRec poses refer to the rig origin.
    centers = poses @ np.r_[box["centroid"], 1]
    yaws = np.arctan2(poses[:, 1, 0], poses[:, 0, 0])
    stamps = rig["T_rig_world_timestamps_us"]
    bundle = dict(
        schema_version=1,
        scene_key=row["clip_id"] + "@t0=AUTO",
        artifact_id=pin,
        rollout_id="recorded-drive",
        ego_length_m=box["dim"][0],
        ego_width_m=box["dim"][1],
        first_driven_timestamp_us=stamps[0],
        frames=[],
        samples=[
            dict(timestamp_us=t, x=x, y=y, z=z, yaw_rad=yaw)
            for t, (x, y, z, _), yaw in zip(stamps, centers, yaws, strict=True)
        ],
    )
    report = score(bundle, ANNOTATIONS, Thresholds())
    assert report["annotated_controls"] > 0
    assert [e["reason"] for e in report["events"]] == expected
