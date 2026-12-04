# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The traffic model switch of the server config and bootstrap."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import alpasim_trafficsim.config
import pytest
from alpasim_trafficsim.grpc.config import (
    TrafficServerConfig,
    resolve_traffic_server_config,
)
from alpasim_trafficsim.grpc.factory import build_servicer
from alpasim_trafficsim.grpc.track_idm_servicer import TrackIdmTrafficServicer
from alpasim_trafficsim.track_idm.config import TrackIdmConfig
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


def _default_server_config():
    cfg = OmegaConf.load(
        Path(alpasim_trafficsim.config.__file__).parent / "server.yaml"
    )
    # Hydra keeps its own node out of the config handed to main().
    cfg.pop("hydra")
    return cfg


def test_default_server_config_runs_track_idm_without_a_scene_folder() -> None:
    server_config = _default_server_config()
    server_config.model = "track_idm"

    cfg = resolve_traffic_server_config(server_config)

    assert cfg.model == "track_idm"
    assert cfg.catk is None
    assert cfg.track_idm == TrackIdmConfig()
    assert isinstance(build_servicer(None, cfg), TrackIdmTrafficServicer)


def test_default_server_config_selects_catk_without_a_scene_folder() -> None:
    cfg = resolve_traffic_server_config(_default_server_config())

    assert cfg.model == "catk"
    assert cfg.catk is not None
    assert cfg.track_idm is None


def test_documented_cli_override_selects_track_idm() -> None:
    """``catk_trafficsim_server model=track_idm server.port=6003`` composes under Hydra."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(Path(alpasim_trafficsim.config.__file__).parent),
        version_base=None,
    ):
        hydra_cfg = compose(
            config_name="server", overrides=["model=track_idm", "server.port=6003"]
        )

    cfg = resolve_traffic_server_config(hydra_cfg)

    assert cfg.model == "track_idm"
    assert cfg.server.port == 6003
    assert cfg.catk is None


def test_catk_block_is_typed_when_catk_is_selected() -> None:
    cfg = resolve_traffic_server_config(
        {
            "catk": {
                "loader": {"num_history_steps": 8},
                "model": {"config_path": "c", "ckpt_path": "k", "token_pkl_dir": "t"},
            }
        }
    )

    assert cfg.model == "catk"
    assert cfg.catk is not None
    assert cfg.catk.loader.num_history_steps == 8
    assert cfg.catk.loader.prediction_steps == 5
    assert cfg.track_idm is None


def test_build_servicer_rejects_unknown_model_and_catk_without_its_block() -> None:
    with pytest.raises(ValueError, match="model must be one of"):
        build_servicer(None, TrafficServerConfig(model="bogus"))
    with pytest.raises(ValueError, match="catk config block"):
        build_servicer(None, TrafficServerConfig(model="catk"))
    with pytest.raises(ValueError, match="track_idm config block"):
        build_servicer(None, TrafficServerConfig(model="track_idm"))


def test_bootstrap_imports_neither_catk_nor_torch_until_catk_is_selected() -> None:
    probe = (
        "import sys\n"
        "import alpasim_trafficsim.grpc.catk_trafficsim\n"
        "loaded = sorted(m for m in sys.modules if m in {\n"
        "    'alpasim_trafficsim.grpc.catk_servicer',\n"
        "    'alpasim_trafficsim.grpc.catk_predictor',\n"
        "    'alpasim_trafficsim.catk.model_adapter',\n"
        "    'alpasim_trafficsim.catk.scene_adapter',\n"
        "    'torch',\n"
        "})\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)
