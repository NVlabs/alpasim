# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Check published annotations against the public scene catalogs."""

import csv
import json
from pathlib import Path

from eval.scenario_rules.core import load_annotations

DATA = Path(__file__).resolve().parents[3] / "data" / "scenario_rules"


def test_public_sidecars_match_catalog_and_load():
    catalog = set()
    for path in (DATA.parent / "scenes").glob("clip_catalog*.csv"):
        with path.open() as stream:
            catalog.update(
                (row["uuid"], row["clip_id"]) for row in csv.DictReader(stream)
            )
    sidecars = list((DATA / "annotations").glob("*.json"))
    assert sidecars
    for path in sidecars:
        scenes = json.loads(path.read_bytes())["scenes"]
        assert scenes
        for key in scenes:
            assert (path.stem, key.split("@t0=")[0]) in catalog
            controls, regions = load_annotations(path.parent, key, path.stem)
            assert controls or regions


def test_public_signal_ignores_turn_only_phase():
    key = "clipgt-f0674f19-6030-4e5c-9031-cd2528c35e06@t0=AUTO"
    for artifact in [
        "5e688ad5-a002-45d7-ab60-0d5ffef5bde8",
        "8a76f19b-d886-4223-86a6-5d2e40fc07da",
        "b849438f-0238-4071-b318-4188df4b99e8",
    ]:
        controls, _ = load_annotations(DATA / "annotations", key, artifact)
        signals = [control for control in controls if control.kind == "traffic_light"]
        assert signals
        assert all(
            phase.arrow == "left" for control in signals for phase in control.signals
        )


def test_shifted_stop_sign_suite_uses_source_clip_annotations():
    suite = DATA.parent / "scenes/scene_suites/public_2601_stop_sign_v0.csv"
    matched = []
    with suite.open() as stream:
        for scene in csv.DictReader(stream):
            clip, pin = scene["clip_id"], scene["uuid"]
            if not (DATA / "annotations" / f"{pin}.json").exists():
                continue
            shifted = int(scene["event_t0_us"]) - 1_000_000
            controls, _ = load_annotations(
                DATA / "annotations", f"{clip}@t0={shifted}", pin
            )
            assert any(c.kind == "stop_sign" for c in controls)
            matched.append(pin)
    assert "4bffde5f-0e7d-4c9e-9d39-f4205361c854" in matched
