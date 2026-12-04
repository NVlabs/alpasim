# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import logging
import subprocess
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from alpasim_wizard.context import (
    TelemetryPorts,
    WizardContext,
    discover_gpu_allocation,
)
from alpasim_wizard.deployment.slurm import SlurmDeployment, mps_daemon
from alpasim_wizard.schema import DebugFlags, RunMethod, RunMode


def _context(
    tmp_path: Path,
    *,
    dry_run: bool = False,
    enable_mps: bool = False,
    gpu_allocation: tuple[int, ...] = (0, 1),
) -> WizardContext:
    cfg = SimpleNamespace(
        wizard=SimpleNamespace(
            log_dir=str(tmp_path),
            dry_run=dry_run,
            timeout=1,
            nr_retries=1,
            run_mode=RunMode.ONESHOT,
            slurm_job_id=123,
            sqshcaches=[],
            slurm_cpu_bind_none=False,
            enable_mps=enable_mps,
            mps_pipe_dir="/tmp/nvidia-mps-123" if enable_mps else None,
            debug_flags=DebugFlags(use_localhost=False),
        )
    )
    return WizardContext(
        cfg=cfg,
        port_assigner=iter(()),
        telemetry_ports=TelemetryPorts(
            workers=(),
            prometheus=6100,
            node_exporter=6101,
            process_exporter=6102,
            dcgm_exporter=6103,
        ),
        gpu_allocation=gpu_allocation,
        scene_list=[],
    )


def _deployment(
    tmp_path: Path,
    *,
    dry_run: bool = False,
    enable_mps: bool = False,
    gpu_allocation: tuple[int, ...] = (0, 1),
) -> SlurmDeployment:
    deployment = SlurmDeployment.__new__(SlurmDeployment)
    deployment.context = _context(
        tmp_path,
        dry_run=dry_run,
        enable_mps=enable_mps,
        gpu_allocation=gpu_allocation,
    )
    return deployment


def _container(uuid: str) -> SimpleNamespace:
    return SimpleNamespace(uuid=uuid)


def _slurm_container(deployment: SlurmDeployment, gpu: int | None) -> SimpleNamespace:
    return SimpleNamespace(
        name="driver",
        uuid="driver-0",
        context=deployment.context,
        service_config=SimpleNamespace(image="driver-image", remap_root=False),
        gpu=gpu,
        environments=[],
        volumes=[],
        workdir=None,
        command="echo ok",
    )


def test_slurm_prepares_host_process_exporter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    exporter = MagicMock()
    monkeypatch.setattr(deployment, "_host_process_exporter", exporter)

    with ExitStack() as stack:
        deployment._prepare_deployment(stack)

    exporter.assert_called_once_with()


def test_slurm_gpu_allocation_prefers_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_STEP_GPUS", "4,6")
    monkeypatch.setenv("SLURM_JOB_GPUS", "0,1,2,3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    assert discover_gpu_allocation(RunMethod.SLURM) == (4, 6)


def test_enroot_gpu_allocation_uses_job_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    monkeypatch.setenv("SLURM_JOB_GPUS", "2,5")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "2")

    assert discover_gpu_allocation(RunMethod.SLURM_ENROOT) == (2, 5)


def test_enroot_gpu_allocation_uses_the_step_of_an_salloc_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.setenv("SLURM_STEP_GPUS", "3")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "1")

    assert discover_gpu_allocation(RunMethod.SLURM_ENROOT) == (3,)


def test_enroot_gpu_allocation_rejects_a_partial_job_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_GPUS", "0,1,2,3")
    monkeypatch.setenv("SLURM_STEP_GPUS", "2,3")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "2")

    with pytest.raises(RuntimeError, match="requires the full job GPU allocation"):
        discover_gpu_allocation(RunMethod.SLURM_ENROOT)


def test_slurm_gpu_allocation_is_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)

    with pytest.raises(KeyError, match=r"SLURM_JOB_GPUS"):
        discover_gpu_allocation(RunMethod.SLURM)


def test_local_gpu_allocation_uses_host_device_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("alpasim_wizard.context.detect_gpus", lambda: 3)

    assert discover_gpu_allocation(RunMethod.DOCKER_COMPOSE) == (0, 1, 2)


def test_local_gpu_allocation_rejects_cuda_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")

    with pytest.raises(RuntimeError, match="local Wizard run"):
        discover_gpu_allocation(RunMethod.DOCKER_COMPOSE)


@pytest.mark.parametrize(
    ("gpu_allocation", "gpu", "expected"),
    [
        ((4, 5, 6, 7), 0, "export CUDA_VISIBLE_DEVICES=4;"),
        ((4, 5, 6, 7), 2, "export CUDA_VISIBLE_DEVICES=6;"),
        ((2, 5), 1, "export CUDA_VISIBLE_DEVICES=5;"),
        ((0, 1, 2, 3), 2, "export CUDA_VISIBLE_DEVICES=2;"),
        ((), None, None),
    ],
)
def test_slurm_run_maps_gpu_slots_to_the_wizard_allocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gpu_allocation: tuple[int, ...],
    gpu: int | None,
    expected: str | None,
) -> None:
    deployment = _deployment(tmp_path, gpu_allocation=gpu_allocation)
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: f"{image}.sqsh",
    )

    command = deployment._to_slurm_run(
        _slurm_container(deployment, gpu), RunMode.ONESHOT
    )

    if expected is None:
        assert "CUDA_VISIBLE_DEVICES" not in command
    else:
        assert expected in command


def test_slurm_run_rejects_gpu_slot_outside_the_wizard_allocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path, gpu_allocation=(4, 5))
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: f"{image}.sqsh",
    )

    with pytest.raises(RuntimeError, match=r"GPU slot 2.*2-GPU allocation"):
        deployment._to_slurm_run(_slurm_container(deployment, gpu=2), RunMode.ONESHOT)


def test_slurm_run_isolates_submit_environment_except_job_id_unless_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: f"{image}.sqsh",
    )

    default_command = deployment._to_slurm_run(
        _slurm_container(deployment, None), RunMode.ONESHOT
    )
    container = _slurm_container(deployment, None)
    container.environments = ["HF_TOKEN", "HOME=/tmp", "XDG_CACHE_HOME=/tmp/.cache"]
    explicit_command = deployment._to_slurm_run(container, RunMode.ONESHOT)

    assert "--export=SLURM_JOB_ID " in default_command
    assert "--export=SLURM_JOB_ID,HF_TOKEN " in explicit_command
    assert "export HOME=/tmp;" in explicit_command
    assert "export XDG_CACHE_HOME=/tmp/.cache;" in explicit_command


@pytest.mark.parametrize(
    (
        "launcher_poll_results",
        "wait_results",
        "expected_launch_count",
        "expect_timeout",
    ),
    [
        ([None, None], [False, TimeoutError("not ready")], 1, True),
        ([1], [False, True], 2, False),
        ([None, 1], [False, TimeoutError("not ready"), True], 2, False),
    ],
    ids=["running-launcher", "exited-launcher", "exit-during-final-wait"],
)
def test_slurm_relaunches_service_only_after_launcher_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    launcher_poll_results: list[int | None],
    wait_results: list[bool | TimeoutError],
    expected_launch_count: int,
    expect_timeout: bool,
) -> None:
    deployment = _deployment(tmp_path)
    deployment.context.cfg.wizard.nr_retries = 2
    renderer = _container("renderer-0")
    runtime = _container("runtime-0")
    initial_process = MagicMock(spec=subprocess.Popen)
    initial_process.poll.side_effect = launcher_poll_results
    replacement_process = MagicMock(spec=subprocess.Popen)
    service_processes = iter([initial_process, replacement_process])
    service_launches = []

    monkeypatch.setattr(
        deployment,
        "get_missing_containers",
        lambda _containers: [renderer],
    )
    monkeypatch.setattr(
        deployment,
        "wait_for_containers",
        MagicMock(side_effect=wait_results),
    )
    monkeypatch.setattr(
        deployment,
        "_get_dispatch_command",
        lambda container, mode: container.uuid,
    )
    monkeypatch.setattr(deployment, "_cleanup_launched_service_steps", lambda _: None)

    def fake_background(command, *, log_dir, dry_run):
        del log_dir, dry_run
        service_launches.append(command)
        return next(service_processes)

    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.dispatch_background",
        fake_background,
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.dispatch_command",
        lambda *args, **kwargs: "",
    )

    if expect_timeout:
        with pytest.raises(TimeoutError, match="not ready"):
            deployment.deploy([renderer], containers_to_start_last=[runtime])
    else:
        deployment.deploy([renderer], containers_to_start_last=[runtime])

    assert service_launches == ["renderer-0"] * expected_launch_count


def test_slurm_cleanup_failure_does_not_mask_runtime_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    deployment = _deployment(tmp_path)
    driver = _container("driver-0")
    runtime = _container("runtime-0")

    monkeypatch.setattr(
        deployment,
        "get_missing_containers",
        lambda containers: containers,
    )
    monkeypatch.setattr(deployment, "wait_for_containers", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        deployment,
        "_get_dispatch_command",
        lambda container, mode: (
            "runtime" if container.uuid == "runtime-0" else "service"
        ),
    )
    monkeypatch.setattr(
        deployment,
        "_get_slurm_cleanup_command",
        lambda container: "cleanup",
    )

    def fake_dispatch(command, *, log_dir, dry_run):
        del log_dir, dry_run
        if command == "runtime":
            raise RuntimeError("runtime failed")
        if command == "cleanup":
            raise RuntimeError("cleanup failed")
        return ""

    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.dispatch_command",
        fake_dispatch,
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.dispatch_background",
        lambda *args, **kwargs: None,
    )

    with caplog.at_level(logging.WARNING, logger="alpasim_wizard.deployment.slurm"):
        with pytest.raises(RuntimeError, match="runtime failed"):
            deployment.deploy([driver], containers_to_start_last=[runtime])

    assert "Failed to clean up SLURM step for driver-0" in caplog.text
    assert "cleanup failed" in caplog.text


def test_slurm_cleans_up_services_when_readiness_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    driver = _container("driver-0")
    runtime = _container("runtime-0")
    cleanup = MagicMock()
    monkeypatch.setattr(deployment, "get_missing_containers", lambda _: [driver])
    monkeypatch.setattr(
        deployment,
        "wait_for_containers",
        MagicMock(side_effect=TimeoutError("not ready")),
    )
    monkeypatch.setattr(deployment, "_get_dispatch_command", lambda c, _: c.uuid)
    monkeypatch.setattr(deployment, "_cleanup_launched_services", cleanup)
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.dispatch_background",
        lambda *args, **kwargs: MagicMock(spec=subprocess.Popen),
    )

    with pytest.raises(TimeoutError, match="not ready"):
        deployment.deploy([driver], containers_to_start_last=[runtime])

    cleanup.assert_called_once()
    assert list(cleanup.call_args.args[0]) == ["driver-0"]


def test_slurm_run_mps_env_and_mount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path, enable_mps=True)
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: f"{image}.sqsh",
    )

    gpu_command = deployment._to_slurm_run(
        _slurm_container(deployment, gpu=1), RunMode.ONESHOT
    )
    assert "export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-123;" in gpu_command
    assert "--container-mounts=/tmp/nvidia-mps-123:/tmp/nvidia-mps-123" in gpu_command

    cpu_command = deployment._to_slurm_run(
        _slurm_container(deployment, gpu=None), RunMode.ONESHOT
    )
    assert "nvidia-mps" not in cpu_command


def test_slurm_run_without_mps_has_no_mps_plumbing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: f"{image}.sqsh",
    )

    command = deployment._to_slurm_run(
        _slurm_container(deployment, gpu=1), RunMode.ONESHOT
    )
    assert "nvidia-mps" not in command


def test_mps_daemon_start_and_stop_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wizard_cfg = _context(tmp_path, enable_mps=True).cfg.wizard
    commands = []

    def fake_dispatch(command, *, log_dir, dry_run):
        del log_dir, dry_run
        commands.append(command)
        return ""

    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.dispatch_command",
        fake_dispatch,
    )

    with mps_daemon(wizard_cfg):
        assert len(commands) == 1

    start, stop, cleanup = commands
    assert "nvidia-cuda-mps-control -d" in start
    assert "CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-123" in start
    assert f"CUDA_MPS_LOG_DIRECTORY={tmp_path}/mps" in start
    assert stop.startswith("echo quit |")
    assert cleanup == "rm -rf /tmp/nvidia-mps-123"


def test_mps_pipe_dir_cleanup_runs_when_daemon_shutdown_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wizard_cfg = _context(tmp_path, enable_mps=True).cfg.wizard
    commands = []

    def fake_dispatch(command, *, log_dir, dry_run):
        del log_dir, dry_run
        commands.append(command)
        if command.startswith("echo quit |"):
            raise RuntimeError("MPS shutdown failed")
        return ""

    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.dispatch_command",
        fake_dispatch,
    )

    with mps_daemon(wizard_cfg):
        pass

    assert commands[1:] == [
        "echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-123 "
        "nvidia-cuda-mps-control",
        "rm -rf /tmp/nvidia-mps-123",
    ]
