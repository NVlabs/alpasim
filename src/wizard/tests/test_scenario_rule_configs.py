# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import json
from pathlib import Path

import alpasim_wizard.setup_omegaconf  # noqa: F401
import yaml
from alpasim_utils.types import ClipDataSource, Scene
from alpasim_wizard.configuration import ConfigurationManager
from hydra import compose, initialize_config_dir
from hydra.core.plugins import Plugins
from hydra_plugins import alpasim_config_discovery

ROOT = Path(__file__).resolve().parents[3]


def test_public_preset_stages_only_selected_artifacts_without_plugins(
    tmp_path, monkeypatch
):
    Plugins.instance()
    monkeypatch.setattr(alpasim_config_discovery, "entry_points", lambda **kwargs: [])
    overrides = [
        "deploy=local",
        "topology=1gpu",
        "driver=vavam",
        f"wizard.log_dir={tmp_path}",
    ]
    with initialize_config_dir(
        config_dir=str(ROOT / "src/wizard/configs"), version_base="1.3"
    ):
        base = compose(config_name="base_config", overrides=overrides)
        cfg = compose(
            config_name="base_config", overrides=[*overrides, "scenario_rules=public"]
        )

    source = next((ROOT / "data/scenario_rules/annotations").glob("*.json"))
    clip = next(iter(json.loads(source.read_text())["scenes"])).split("@t0=")[0]
    scenes = [
        Scene(ClipDataSource(clip, source.stem), "AUTO"),
        Scene(ClipDataSource("other", "unannotated"), "AUTO"),
    ]
    manager = ConfigurationManager(str(tmp_path))
    manager._generate_eval_config(base, scenes)
    scorers = yaml.safe_load((tmp_path / "eval-config.yaml").read_text())["scorers"]
    assert not scorers.get("scenario_rules", {}).get("annotations_path")
    manager._generate_eval_config(cfg, scenes)
    config_path = tmp_path / "eval-config.yaml"
    first = config_path.read_bytes()
    path = Path(yaml.safe_load(first)["scorers"]["scenario_rules"]["annotations_path"])
    staged = tmp_path / path.relative_to("/mnt/log_dir")
    assert [p.name for p in staged.iterdir()] == [source.name]
    assert (staged / source.name).read_bytes() == source.read_bytes()
    manager._generate_eval_config(cfg, list(reversed(scenes)))
    assert config_path.read_bytes() == first
