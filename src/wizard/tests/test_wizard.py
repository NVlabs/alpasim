# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from alpasim_wizard.__main__ import run_wizard
from alpasim_wizard.context import TelemetryPorts, WizardContext, create_port_assigner
from alpasim_wizard.schema import RunMethod, RunMode
from alpasim_wizard.wizard import AlpasimWizard


def test_wizard_claims_fixed_runtime_port_before_assigning_ports(
    monkeypatch: pytest.MonkeyPatch, unused_tcp_port: int
) -> None:
    port = unused_tcp_port
    cfg = SimpleNamespace(
        wizard=SimpleNamespace(
            run_method=RunMethod.SLURM,
            run_mode=RunMode.SERVER,
            run_sim_services=["runtime"],
            slurm_job_id=123,
            dry_run=False,
            runtime_server_port=port,
            baseport=port,
            prometheus=SimpleNamespace(start_prometheus=False, file_sd_dir=None),
        ),
        runtime=SimpleNamespace(nr_workers=1),
        ego_hoods=SimpleNamespace(carlines=None),
    )
    monkeypatch.setattr("alpasim_wizard.context.discover_gpu_allocation", lambda _: ())

    def fetch_scenes(_):
        with ExitStack() as contender:
            assert next(create_port_assigner(port, claims=contender)) > port
        return SimpleNamespace(accepted_scenes=[]), {}

    monkeypatch.setattr("alpasim_wizard.context.fetch_scenes", fetch_scenes)
    monkeypatch.setattr("alpasim_wizard.context.setup_directories", lambda _: None)

    with ExitStack() as first, ExitStack() as second:
        context = WizardContext.create(cfg, first)
        assert context.telemetry_ports.workers[0] > port

        cfg.wizard.slurm_job_id = 456
        with pytest.raises(RuntimeError) as error:
            WizardContext.create(cfg, second)
        assert str(error.value) == (
            f"Wizard could not claim requested runtime TCP port {port} "
            f"(Slurm job 456, pid {os.getpid()})"
        )


@pytest.mark.parametrize("runtime_started", [False, True])
def test_wizard_claims_only_active_telemetry_ports(
    monkeypatch: pytest.MonkeyPatch, runtime_started: bool
) -> None:
    baseport = 31000
    fixed_port = baseport + 1 if runtime_started else None
    cfg = SimpleNamespace(
        wizard=SimpleNamespace(
            run_method=RunMethod.SLURM,
            run_mode=RunMode.SERVER if runtime_started else RunMode.ONESHOT,
            run_sim_services=["runtime"] if runtime_started else ["driver"],
            dry_run=False,
            slurm_job_id=123,
            baseport=baseport,
            runtime_server_port=fixed_port,
            prometheus=SimpleNamespace(start_prometheus=False, file_sd_dir=None),
        ),
        runtime=SimpleNamespace(nr_workers=1),
        ego_hoods=SimpleNamespace(carlines=None),
    )
    claimed: set[int] = set()

    def claim(port: int, _stack: ExitStack) -> bool:
        if port in claimed:
            return False
        claimed.add(port)
        return True

    monkeypatch.setattr("alpasim_wizard.context._claim_port", claim)
    monkeypatch.setattr("alpasim_wizard.context._is_port_open", lambda _: True)
    monkeypatch.setattr("alpasim_wizard.context.discover_gpu_allocation", lambda _: ())
    monkeypatch.setattr(
        "alpasim_wizard.context.fetch_scenes",
        lambda _: (SimpleNamespace(accepted_scenes=[]), {}),
    )
    monkeypatch.setattr("alpasim_wizard.context.setup_directories", lambda _: None)

    with ExitStack() as stack:
        ports = WizardContext.create(cfg, stack).telemetry_ports
        assert ports.workers == (baseport,)
        assert ports.prometheus not in claimed
        assert (baseport in claimed) == runtime_started
        assert {
            ports.node_exporter,
            ports.process_exporter,
            ports.dcgm_exporter,
        } <= claimed
        if fixed_port is not None:
            assert fixed_port in claimed


@pytest.mark.parametrize(
    ("run_method", "selected_constructor"),
    [
        (RunMethod.SLURM, "SlurmDeployment"),
        (RunMethod.SLURM_ENROOT, "SlurmEnrootDeployment"),
    ],
)
def test_wizard_selects_slurm_deployment_from_run_method(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_method: RunMethod,
    selected_constructor: str,
) -> None:
    context = WizardContext(
        cfg=SimpleNamespace(
            wizard=SimpleNamespace(
                driver_code_hash=None,
                log_dir=str(tmp_path),
                run_method=run_method,
                slurm_job_id=123,
            )
        ),
        port_assigner=iter(()),
        telemetry_ports=TelemetryPorts((), 6101, 6102, 6103, 6104),
        gpu_allocation=(),
    )
    docker_deployment = MagicMock()
    slurm_deployment = MagicMock()
    slurm_enroot_deployment = MagicMock()
    constructors = {
        "SlurmDeployment": MagicMock(return_value=slurm_deployment),
        "SlurmEnrootDeployment": MagicMock(return_value=slurm_enroot_deployment),
    }
    config_manager = MagicMock()
    monkeypatch.setattr(
        "alpasim_wizard.wizard.DockerComposeDeployment",
        MagicMock(return_value=docker_deployment),
    )
    for name, constructor in constructors.items():
        monkeypatch.setattr(f"alpasim_wizard.wizard.{name}", constructor)
    monkeypatch.setattr(
        "alpasim_wizard.wizard.ConfigurationManager",
        MagicMock(return_value=config_manager),
    )

    AlpasimWizard(context).cast()

    selected_deployment = (
        slurm_deployment
        if selected_constructor == "SlurmDeployment"
        else slurm_enroot_deployment
    )
    constructors[selected_constructor].assert_called_once_with(context)
    selected_deployment.deploy_all_services.assert_called_once_with()
    config_manager.generate_all.assert_called_once_with(
        selected_deployment.container_set,
        context,
    )


def test_wizard_rejects_direct_enroot_without_slurm_allocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = SimpleNamespace(
        cfg=SimpleNamespace(
            wizard=SimpleNamespace(
                driver_code_hash=None,
                log_dir=str(tmp_path),
                run_method=RunMethod.SLURM_ENROOT,
                slurm_job_id=0,
            )
        )
    )
    monkeypatch.setattr(
        "alpasim_wizard.wizard.DockerComposeDeployment",
        MagicMock(),
    )

    with pytest.raises(ValueError, match="active Slurm allocation"):
        AlpasimWizard(context).cast()


def test_run_wizard_starts_mps_before_scene_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []

    @contextmanager
    def fake_mps_daemon(wizard_cfg):
        events.append(("mps_start", wizard_cfg.mps_pipe_dir))
        yield
        events.append("mps_stop")

    def fake_context(cfg, stack):
        stack.callback(events.append, "claims_released")
        return SimpleNamespace(cfg=cfg)

    monkeypatch.setattr("alpasim_wizard.__main__.mps_daemon", fake_mps_daemon)
    monkeypatch.setattr("alpasim_wizard.__main__.validate_config", lambda cfg: None)
    monkeypatch.setattr(
        "alpasim_wizard.__main__.update_scene_config",
        lambda cfg: events.append("scenes"),
    )
    monkeypatch.setattr(WizardContext, "create", fake_context)
    monkeypatch.setattr(AlpasimWizard, "cast", lambda self: events.append("cast"))
    cfg = SimpleNamespace(
        wizard=SimpleNamespace(
            log_dir=str(tmp_path),
            slurm_job_id=123,
            enable_mps=True,
            mps_pipe_dir=None,
        )
    )

    run_wizard(cfg)

    assert events == [
        ("mps_start", "/tmp/nvidia-mps-123"),
        "scenes",
        "cast",
        "claims_released",
        "mps_stop",
    ]
