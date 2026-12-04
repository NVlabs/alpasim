# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

from pathlib import Path

import alpasim_wizard.setup_omegaconf  # noqa: F401
import pytest
from alpasim_wizard.configuration import ConfigurationManager
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


def _compose_config(*overrides: str):
    config_dir = Path(__file__).parents[1] / "configs"
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        return compose(config_name="base_config.yaml", overrides=list(overrides))


def test_track_idm_group_runs_one_cpu_container_that_covers_every_rollout(
    tmp_path: Path,
) -> None:
    cfg = _compose_config(
        "deploy=local",
        "topology=8gpu_12rollouts",
        "driver=alpamayo1",
        "trafficsim=track_idm",
        f"wizard.log_dir={tmp_path}",
    )

    assert cfg.runtime.endpoints.trafficsim.skip is False
    assert cfg.services.trafficsim.gpus is None
    assert cfg.services.trafficsim.image == cfg.services.runtime.image
    assert cfg.services.trafficsim.command[0] == "uv run catk_trafficsim_server"
    assert not any("usdz_folder" in part for part in cfg.services.trafficsim.command)
    assert cfg.trafficsim.model == "track_idm"
    assert "catk" not in cfg.trafficsim
    # One container, so its slot count and thread pool must cover the whole topology.
    assert cfg.runtime.endpoints.trafficsim.n_concurrent_rollouts >= 12
    assert cfg.trafficsim.server.max_workers == (
        cfg.runtime.endpoints.trafficsim.n_concurrent_rollouts
    )


@pytest.mark.parametrize(
    ("driver", "control_timestep_us"),
    [("alpamayo1", 100_000), ("vavam", 500_000), ("manual", 200_000)],
)
def test_track_idm_step_is_the_runtime_control_timestep_in_the_written_config(
    tmp_path: Path, driver: str, control_timestep_us: int
) -> None:
    cfg = _compose_config(
        "deploy=local",
        "topology=8gpu_12rollouts",
        f"driver={driver}",
        "trafficsim=track_idm",
        f"wizard.log_dir={tmp_path}",
    )
    assert cfg.runtime.simulation_config.control_timestep_us == control_timestep_us

    ConfigurationManager(str(tmp_path))._generate_trafficsim_config(cfg)

    written = OmegaConf.load(tmp_path / "trafficsim-config.yaml")
    assert written.track_idm.time_step_us == control_timestep_us
    assert written.model == "track_idm"


def test_catk_group_keeps_its_gpu_slots() -> None:
    cfg = _compose_config(
        "deploy=local",
        "topology=8gpu_12rollouts",
        "driver=vavam",
        "trafficsim=catk",
        "wizard.log_dir=/tmp/alpasim-test",
    )

    assert cfg.services.trafficsim.gpus == [0, 1]
    assert "model" not in cfg.trafficsim
    assert "usdz_folder" not in cfg.trafficsim.catk.loader
    assert cfg.runtime.endpoints.trafficsim.n_concurrent_rollouts == 6
