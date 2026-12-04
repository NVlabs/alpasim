# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from alpasim_wizard.context import (
    TelemetryPorts,
    WizardContext,
    discover_gpu_allocation,
)
from alpasim_wizard.deployment.slurm_enroot import SlurmEnrootDeployment
from alpasim_wizard.schema import RunMethod, RunMode
from alpasim_wizard.services import VolumeMount
from alpasim_wizard.telemetry.slurm_process_exporter import (
    MetricsHandler,
    MetricsServer,
)


def _context(
    tmp_path: Path,
    *,
    dry_run: bool = False,
    enable_mps: bool = False,
    node_local_sqsh_cache_dir: str | None = None,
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
            fuse_dir="/cache/fuse-tools",
            node_local_sqsh_cache_dir=node_local_sqsh_cache_dir,
            node_local_sqsh_cache_max_gib=500,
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
    node_local_sqsh_cache_dir: str | None = None,
    gpu_allocation: tuple[int, ...] = (0, 1),
) -> SlurmEnrootDeployment:
    deployment = SlurmEnrootDeployment.__new__(SlurmEnrootDeployment)
    deployment.context = _context(
        tmp_path,
        dry_run=dry_run,
        enable_mps=enable_mps,
        node_local_sqsh_cache_dir=node_local_sqsh_cache_dir,
        gpu_allocation=gpu_allocation,
    )
    deployment._staged_sqsh_paths = {}
    deployment._gpu_uuids = None
    deployment._command_rc_path = None
    deployment.container_set = SimpleNamespace(
        sim=[],
        prometheus=SimpleNamespace(gpu=None),
        runtime=None,
    )
    return deployment


def _container(
    deployment: SlurmEnrootDeployment,
    gpu: int | None,
) -> SimpleNamespace:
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


def test_enroot_run_uses_sqsh_and_preserves_container_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0],
            0,
            stdout="\n".join(f"{index}, GPU-{index}" for index in range(8)),
        ),
    )
    deployment = _deployment(
        tmp_path,
        enable_mps=True,
        gpu_allocation=(4, 5, 6, 7),
    )
    container = _container(deployment, gpu=2)
    container.service_config.remap_root = True
    container.environments = ["HF_TOKEN", "HOME=/tmp"]
    container.volumes = [VolumeMount("/host/data", "/container/data")]
    container.workdir = "/workspace"
    container.command = "echo $$HOME"
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: "/cache/driver.sqsh",
    )

    command = deployment._to_enroot_run(container, RunMode.ONESHOT)

    assert command.startswith(
        "ENROOT_MOUNT_HOME=no "
        "PATH=/cache/fuse-tools/bin:$PATH "
        "LD_LIBRARY_PATH=/cache/fuse-tools/lib"
        "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} "
        "ENROOT_RUNTIME_PATH=/tmp/alpasim-enroot-runtime-123/driver-0 "
        "enroot start --rw"
    )
    assert " --root " in command
    # Enroot 4 would pass the command to the image entrypoint; the start script runs it.
    rc_path = tmp_path / "enroot-configs" / "command-rc.sh"
    assert f" --rc={rc_path} " in command
    assert rc_path.read_text().endswith('exec "$@"\n')
    # Later launches reuse the script instead of rewriting it under starting services.
    rc_path.write_text("in use")
    assert f" --rc={rc_path} " in deployment._to_enroot_run(container, RunMode.ONESHOT)
    assert rc_path.read_text() == "in use"
    assert "srun" not in command
    assert "ENROOT_DATA_PATH" not in command
    assert "--conf=" not in command
    assert "--mount=/host/data:/container/data:none:x-create=auto,bind,rw" in command
    assert (
        "--mount=/tmp/nvidia-mps-123:/tmp/nvidia-mps-123:none:"
        "x-create=auto,bind,rw" in command
    )
    assert "--env=HF_TOKEN" in command
    assert "--env=HOME=/tmp" in command
    assert "--env=SLURM_JOB_ID" in command
    assert "ALPASIM_PHYSICAL_GPU_INDEX" not in command
    assert "--env=CUDA_VISIBLE_DEVICES=GPU-6" in command
    assert "--env=NVIDIA_VISIBLE_DEVICES=GPU-6" in command
    assert "--env=CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-123" in command
    assert "cd /workspace && echo $HOME" in command
    assert "/cache/driver.sqsh" in command
    assert f"> {tmp_path}/txt-logs/out-123-attempt-0-driver-0-log.txt 2>&1" in command


def test_enroot_run_resolves_gpu_uuid_from_a_renumbered_multi_gpu_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nvidia_smi_calls = []

    def fake_nvidia_smi(*args, **kwargs):
        nvidia_smi_calls.append(args[0])
        return subprocess.CompletedProcess(
            args[0], 0, stdout="0, GPU-physical-4\n1, GPU-physical-6\n"
        )

    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.subprocess.run",
        fake_nvidia_smi,
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: "/cache/driver.sqsh",
    )
    deployment = _deployment(tmp_path, gpu_allocation=(4, 6))

    first_command = deployment._to_enroot_run(
        _container(deployment, gpu=0), RunMode.ONESHOT
    )
    second_command = deployment._to_enroot_run(
        _container(deployment, gpu=1), RunMode.ONESHOT
    )

    assert "--env=NVIDIA_VISIBLE_DEVICES=GPU-physical-4" in first_command
    assert "--env=NVIDIA_VISIBLE_DEVICES=GPU-physical-6" in second_command
    assert "--env=CUDA_VISIBLE_DEVICES=GPU-physical-4" in first_command
    assert "--env=CUDA_VISIBLE_DEVICES=GPU-physical-6" in second_command
    assert nvidia_smi_calls == [
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"]
    ]


def test_enroot_run_uses_full_job_pool_when_step_gpu_mask_is_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_GPUS", "1,2,3")
    monkeypatch.setenv("SLURM_STEP_GPUS", "2,3")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0],
            0,
            stdout="0, GPU-job-1\n1, GPU-job-2\n2, GPU-job-3\n",
        ),
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: "/cache/driver.sqsh",
    )
    deployment = _deployment(
        tmp_path, gpu_allocation=discover_gpu_allocation(RunMethod.SLURM_ENROOT)
    )

    command = deployment._to_enroot_run(_container(deployment, gpu=2), RunMode.ONESHOT)

    assert "--env=NVIDIA_VISIBLE_DEVICES=GPU-job-3" in command
    assert "--env=CUDA_VISIBLE_DEVICES=GPU-job-3" in command


def test_enroot_run_rejects_an_ambiguous_gpu_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout="4, GPU-physical-4\n7, GPU-outside-allocation\n"
        ),
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: "/cache/driver.sqsh",
    )
    deployment = _deployment(tmp_path, gpu_allocation=(4, 5))

    with pytest.raises(RuntimeError, match="Cannot reconcile Slurm GPU allocation"):
        deployment._to_enroot_run(_container(deployment, gpu=0), RunMode.ONESHOT)


def test_enroot_runtime_paths_are_isolated_per_service(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path)

    first = _container(deployment, gpu=None)
    second = _container(deployment, gpu=None)
    second.uuid = "driver-1"

    assert deployment._enroot_runtime_path(first) == Path(
        "/tmp/alpasim-enroot-runtime-123/driver-0"
    )
    assert deployment._enroot_runtime_path(second) == Path(
        "/tmp/alpasim-enroot-runtime-123/driver-1"
    )


def test_enroot_runtime_cleanup_removes_job_scoped_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    runtime_root = tmp_path / "runtime"
    (runtime_root / "driver-0").mkdir(parents=True)
    monkeypatch.setattr(deployment, "_enroot_runtime_root", lambda: runtime_root)

    deployment._cleanup_enroot_runtime_paths()

    assert not runtime_root.exists()


def test_enroot_starts_process_exporter_on_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path, gpu_allocation=(4, 6))
    deployment.container_set.sim = [
        SimpleNamespace(gpu=0),
        SimpleNamespace(gpu=1),
        SimpleNamespace(gpu=1),
    ]
    process = MagicMock(spec=subprocess.Popen)
    process.poll.return_value = None
    commands = []

    def fake_dispatch(command, *, log_dir, dry_run):
        commands.append((command, log_dir, dry_run))
        return process

    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.dispatch_background",
        fake_dispatch,
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.terminate_process",
        lambda candidate: commands.append(("stop", candidate)),
    )
    monkeypatch.setattr(deployment, "_wait_for_host_exporter", MagicMock())

    with deployment._host_process_exporter():
        pass

    command, log_dir, dry_run = commands[0]
    assert command.startswith("exec ")
    assert "alpasim_wizard.telemetry.slurm_process_exporter" in command
    assert "--job-id=123" in command
    assert "--port=6102" in command
    assert "--procfs=/proc" in command
    assert "--cgroupfs=/sys/fs/cgroup" in command
    assert "--gpu-index=4" in command
    assert "--gpu-index=6" in command
    assert command.count("--gpu-index=") == 2
    assert Path(log_dir) == tmp_path
    assert not dry_run
    deployment._wait_for_host_exporter.assert_called_once_with(process)
    assert commands[1] == ("stop", process)


def test_enroot_exporter_command_preserves_process_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    wait = MagicMock(side_effect=lambda process: process.wait(timeout=10))
    monkeypatch.setattr(deployment, "_wait_for_host_exporter", wait)

    with socket.socket() as occupied:
        occupied.bind(("0.0.0.0", 0))
        port = occupied.getsockname()[1]
        deployment.context.telemetry_ports.process_exporter = port
        with deployment._host_process_exporter():
            pass

    wait.assert_called_once()
    process = wait.call_args.args[0]
    assert process.returncode == 1
    output = (tmp_path / "txt-logs/os_dispatch_output.txt").read_text()
    assert (
        f"Host process exporter could not bind TCP port {port} "
        f"(Slurm job 123, pid {process.pid})"
    ) in output


def test_enroot_rejects_host_process_exporter_startup_failure(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path)
    process = MagicMock(spec=subprocess.Popen)
    process.pid = 42
    process.poll.return_value = 1

    with pytest.raises(
        RuntimeError,
        match=r"exited during startup on TCP port 6102 \(Slurm job 123, pid 42\) with status 1",
    ):
        deployment._wait_for_host_exporter(process)


@contextmanager
def _serve_exporter(deployment, handler):
    with MetricsServer(("127.0.0.1", 0), handler) as exporter:
        deployment.context.telemetry_ports.process_exporter = exporter.server_port
        thread = Thread(target=exporter.serve_forever)
        thread.start()
        try:
            yield exporter
        finally:
            exporter.shutdown()
            thread.join()


def _running_exporter(pid):
    process = MagicMock(spec=subprocess.Popen)
    process.pid = pid
    process.poll.return_value = None
    return process


def test_wait_for_host_exporter_rejects_a_cut_off_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CutOffReply(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.end_headers()
            self.wfile.write(b"42")

    deployment = _deployment(tmp_path)
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm._HOST_EXPORTER_START_TIMEOUT_SECONDS", 0.2
    )
    with _serve_exporter(deployment, CutOffReply):
        with pytest.raises(TimeoutError, match="did not become ready"):
            deployment._wait_for_host_exporter(_running_exporter(42))


def test_wait_for_host_exporter_bounds_the_whole_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    finished_reply = Event()

    class SlowReply(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            pieces = (
                b"HTTP/1.0 ",
                b"200 OK\r\n",
                b"Content-",
                b"Length: ",
                b"2\r\n",
                b"\r\n",
                b"42",
            )
            with suppress(BrokenPipeError, ConnectionResetError):
                for piece in pieces:
                    self.wfile.write(piece)
                    time.sleep(0.04)
                finished_reply.set()

    deployment = _deployment(tmp_path)
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm._HOST_EXPORTER_START_TIMEOUT_SECONDS", 0.16
    )
    with _serve_exporter(deployment, SlowReply):
        with pytest.raises(TimeoutError, match="did not become ready"):
            deployment._wait_for_host_exporter(_running_exporter(42))
        assert not finished_reply.is_set()


def test_exporter_health_answers_while_metrics_are_collected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    collecting = Event()
    release = Event()

    def discover_pids(*_):
        collecting.set()
        assert release.wait(5)
        return set()

    def scrape(port: int) -> int:
        connection = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            connection.request("GET", "/metrics")
            with connection.getresponse() as response:
                response.read()
                return response.status
        finally:
            connection.close()

    deployment = _deployment(tmp_path)
    monkeypatch.setattr(MetricsHandler, "cache_until", 0.0)
    monkeypatch.setattr(MetricsHandler, "cache_body", b"")
    monkeypatch.setattr(
        "alpasim_wizard.telemetry.slurm_process_exporter.discover_pids", discover_pids
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm._HOST_EXPORTER_START_TIMEOUT_SECONDS", 0.4
    )
    with (
        _serve_exporter(deployment, MetricsHandler) as exporter,
        ThreadPoolExecutor() as pool,
    ):
        exporter.job_id = "123"
        exporter.procfs = exporter.cgroupfs = tmp_path
        exporter.cache_seconds = 5
        exporter.gpu_indices = ()
        result = pool.submit(scrape, exporter.server_port)
        try:
            assert collecting.wait(2)
            deployment._wait_for_host_exporter(_running_exporter(os.getpid()))
            assert not result.done()
        finally:
            release.set()
        assert result.result(timeout=2) == 200


def test_wait_for_host_exporter_rejects_another_exporter_on_the_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployment = _deployment(tmp_path)
    with MetricsServer(("127.0.0.1", 0), MetricsHandler) as exporter:
        deployment.context.telemetry_ports.process_exporter = exporter.server_port
        thread = Thread(target=exporter.serve_forever)
        thread.start()
        try:
            process = MagicMock(spec=subprocess.Popen)
            process.poll.return_value = None
            process.pid = os.getpid()
            deployment._wait_for_host_exporter(process)

            process.pid += 1
            monkeypatch.setattr(
                "alpasim_wizard.deployment.slurm._HOST_EXPORTER_START_TIMEOUT_SECONDS",
                0.3,
            )
            with pytest.raises(TimeoutError, match="did not become ready"):
                deployment._wait_for_host_exporter(process)
        finally:
            exporter.shutdown()
            thread.join()


def test_wait_for_host_exporter_rejects_a_longer_body_with_the_expected_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployment = _deployment(tmp_path)
    process = MagicMock(spec=subprocess.Popen)
    process.pid = 42
    process.poll.return_value = None
    connection = MagicMock()
    response = connection.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.getheader.return_value = "2"
    response.read.side_effect = BytesIO(b"420").read
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.HTTPConnection", lambda *a, **kw: connection
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm._HOST_EXPORTER_START_TIMEOUT_SECONDS", 0.3
    )

    with pytest.raises(TimeoutError, match="did not become ready"):
        deployment._wait_for_host_exporter(process)
    response.read.assert_called_with(3)


def test_enroot_cleanup_terminates_service_processes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    container = _container(deployment, gpu=None)
    process = MagicMock(spec=subprocess.Popen)
    terminated = []
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.terminate_process",
        terminated.append,
    )

    deployment._cleanup_launched_services(
        {container.uuid: (container, process)},
    )

    assert terminated == [process]


def test_enroot_prepares_launcher_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    calls = []
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.ensure_fuse_tools",
        lambda path: calls.append(path),
    )
    monkeypatch.setattr(deployment, "_host_process_exporter", MagicMock())
    monkeypatch.setattr(deployment, "_cleanup_enroot_runtime_paths", MagicMock())

    with ExitStack() as stack:
        deployment._prepare_deployment(stack)

    assert calls == ["/cache/fuse-tools"]
    deployment._host_process_exporter.assert_called_once_with()
    deployment._cleanup_enroot_runtime_paths.assert_called_once_with()


def test_enroot_dry_run_validates_cache_without_provisioning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    deployment = _deployment(
        tmp_path,
        dry_run=True,
        node_local_sqsh_cache_dir=str(cache_dir),
    )
    ensure_tools = MagicMock()
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.ensure_fuse_tools",
        ensure_tools,
    )
    monkeypatch.setattr(deployment, "_host_process_exporter", MagicMock())

    with ExitStack() as stack:
        deployment._prepare_deployment(stack)

    ensure_tools.assert_not_called()
    assert not cache_dir.exists()

    deployment.context.cfg.wizard.node_local_sqsh_cache_max_gib = 0
    with pytest.raises(ValueError, match="must be positive"):
        with ExitStack() as stack:
            deployment._prepare_deployment(stack)


def test_enroot_stages_sqsh_in_node_local_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source" / "alpasim_abc123.sqsh"
    source.parent.mkdir()
    source.write_bytes(b"immutable squash image")
    cache_dir = tmp_path / "cache"
    deployment = _deployment(
        tmp_path,
        node_local_sqsh_cache_dir=str(cache_dir),
    )
    container = _container(deployment, gpu=None)
    deployment.container_set = SimpleNamespace(
        sim=[container],
        prometheus=container,
        runtime=None,
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: str(source),
    )

    cache_config = deployment._node_local_cache_config()
    assert cache_config is not None
    deployment._stage_sqsh_images(*cache_config)

    cached_image = deployment._cache_destination(cache_dir, source)
    assert cached_image.read_bytes() == source.read_bytes()
    assert deployment._sqsh_path(container) == str(cached_image)
    assert cache_dir.stat().st_mode & 0o777 == 0o700
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.subprocess.run",
        MagicMock(side_effect=AssertionError("cache hit must not copy")),
    )

    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.time.time_ns",
        lambda: source.stat().st_ctime_ns + 2_000_000_000,
    )
    deployment._stage_sqsh_images(*cache_config)
    original_digest = SlurmEnrootDeployment._sqsh_digest

    def digest(path: Path) -> str:
        assert path != source, "unchanged source must reuse its verified digest"
        return original_digest(path)

    monkeypatch.setattr(SlurmEnrootDeployment, "_sqsh_digest", staticmethod(digest))
    # A new deployment object proves metadata survives process/run restarts.
    restarted = _deployment(tmp_path, node_local_sqsh_cache_dir=str(cache_dir))
    restarted.container_set = deployment.container_set
    restarted._stage_sqsh_images(*cache_config)


def test_enroot_rehashes_sources_verified_inside_coarse_timestamp_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.sqsh"
    source.write_bytes(b"first")
    fingerprint = SlurmEnrootDeployment._sqsh_fingerprint(source)
    fingerprint[3:] = [1_000_000_000, 1_000_000_000]
    monkeypatch.setattr(
        SlurmEnrootDeployment, "_sqsh_fingerprint", lambda _: fingerprint
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.time.time_ns", lambda: 1_500_000_000
    )
    records = {}
    first_digest = SlurmEnrootDeployment._cached_sqsh_digest(source, records)

    # A same-size write within the coarse ctime tick leaves the fingerprint unchanged.
    source.write_bytes(b"other")
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.time.time_ns", lambda: 3_000_000_000
    )
    digest = SlurmEnrootDeployment._cached_sqsh_digest(source, records)
    assert digest == hashlib.sha256(b"other").hexdigest()
    assert digest != first_digest

    monkeypatch.setattr(
        SlurmEnrootDeployment,
        "_sqsh_digest",
        MagicMock(side_effect=AssertionError("stable source must reuse its digest")),
    )
    assert SlurmEnrootDeployment._cached_sqsh_digest(source, records) == digest


def test_enroot_revalidates_same_size_changes_with_restored_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Source replacement and cached-file corruption cannot reuse an old digest."""
    source = tmp_path / "source.sqsh"
    source.write_bytes(b"first")
    cache_dir = tmp_path / "cache"
    deployment = _deployment(tmp_path, node_local_sqsh_cache_dir=str(cache_dir))
    container = _container(deployment, gpu=None)
    deployment.container_set = SimpleNamespace(
        sim=[container], prometheus=container, runtime=None
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: str(source),
    )
    cache_config = deployment._node_local_cache_config()
    assert cache_config is not None
    deployment._stage_sqsh_images(*cache_config)
    original_destination = Path(deployment._sqsh_path(container))
    original_stat = source.stat()
    source.write_bytes(b"other")
    os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    deployment._stage_sqsh_images(*cache_config)
    replacement = Path(deployment._sqsh_path(container))
    assert replacement != original_destination
    assert replacement.read_bytes() == b"other"

    cached_stat = replacement.stat()
    replacement.write_bytes(b"wrong")
    os.utime(replacement, ns=(cached_stat.st_atime_ns, cached_stat.st_mtime_ns))
    deployment._stage_sqsh_images(*cache_config)
    assert replacement.read_bytes() == b"other"


def _staging_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: Path
) -> SlurmEnrootDeployment:
    deployment = _deployment(
        tmp_path, node_local_sqsh_cache_dir=str(tmp_path / "cache")
    )
    container = _container(deployment, gpu=None)
    deployment.container_set = SimpleNamespace(
        sim=[container], prometheus=container, runtime=None
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: str(source),
    )
    return deployment


def _stage(deployment: SlurmEnrootDeployment) -> Path:
    cache_config = deployment._node_local_cache_config()
    assert cache_config is not None
    deployment._stage_sqsh_images(*cache_config)
    (staged,) = set(deployment._staged_sqsh_paths.values())
    return Path(staged)


def test_enroot_reuses_the_digest_of_an_unchanged_cached_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.sqsh"
    source.write_bytes(b"image")
    later_ns = time.time_ns() + 10_000_000_000
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.time.time_ns", lambda: later_ns
    )
    deployment = _staging_deployment(tmp_path, monkeypatch, source)
    _stage(deployment)  # copies the image
    copy = _stage(deployment)  # hashes the copy once and records its identity
    copy_mtime_ns = copy.stat().st_mtime_ns

    monkeypatch.setattr(
        SlurmEnrootDeployment,
        "_sqsh_digest",
        MagicMock(side_effect=AssertionError("unchanged images must not be hashed")),
    )
    assert _stage(_staging_deployment(tmp_path, monkeypatch, source)) == copy
    assert copy.stat().st_mtime_ns == copy_mtime_ns


def test_enroot_rehashes_a_cached_copy_changed_after_its_digest_was_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.sqsh"
    source.write_bytes(b"image")
    later_ns = time.time_ns() + 10_000_000_000
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm_enroot.time.time_ns", lambda: later_ns
    )
    deployment = _staging_deployment(tmp_path, monkeypatch, source)
    _stage(deployment)
    copy = _stage(deployment)

    # The faked clock says the digest is 10 s old. Let the coarse kernel clock
    # advance too, so the write below gets a later ctime, as a real later write does.
    time.sleep(0.05)
    # A same-size write with restored mtime still changes the copy's ctime.
    copy_stat = copy.stat()
    copy.write_bytes(b"wrong")
    os.utime(copy, ns=(copy_stat.st_atime_ns, copy_stat.st_mtime_ns))
    assert _stage(deployment) == copy
    assert copy.read_bytes() == b"image"


def test_enroot_refreshes_the_eviction_age_of_a_day_old_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.sqsh"
    source.write_bytes(b"image")
    deployment = _staging_deployment(tmp_path, monkeypatch, source)
    copy = _stage(deployment)
    two_days_ago_ns = time.time_ns() - 2 * 24 * 3600 * 1_000_000_000
    os.utime(copy, ns=(two_days_ago_ns, two_days_ago_ns))

    assert _stage(deployment) == copy
    assert copy.stat().st_mtime_ns > two_days_ago_ns


def test_enroot_replaces_incomplete_cached_sqsh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source" / "alpasim_abc123.sqsh"
    source.parent.mkdir()
    source.write_bytes(b"complete squash image")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    deployment = _deployment(
        tmp_path,
        node_local_sqsh_cache_dir=str(cache_dir),
    )
    cached_image = deployment._cache_destination(cache_dir, source)
    cached_image.write_bytes(b"incomplete")
    container = _container(deployment, gpu=None)
    deployment.container_set = SimpleNamespace(
        sim=[container],
        prometheus=container,
        runtime=None,
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: str(source),
    )

    cache_config = deployment._node_local_cache_config()
    assert cache_config is not None
    deployment._stage_sqsh_images(*cache_config)

    assert cached_image.read_bytes() == source.read_bytes()
    assert not list(cache_dir.glob("*.partial"))


def test_enroot_evicts_old_sqsh_when_cache_is_full(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source" / "current.sqsh"
    source.parent.mkdir()
    source.write_bytes(b"new")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    old_image = cache_dir / "old.sqsh"
    old_image.write_bytes(b"old")
    deployment = _deployment(
        tmp_path,
        node_local_sqsh_cache_dir=str(cache_dir),
    )
    deployment.context.cfg.wizard.node_local_sqsh_cache_max_gib = 5 / 1024**3
    container = _container(deployment, gpu=None)
    deployment.container_set = SimpleNamespace(
        sim=[container],
        prometheus=container,
        runtime=None,
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: str(source),
    )

    cache_config = deployment._node_local_cache_config()
    assert cache_config is not None
    deployment._stage_sqsh_images(*cache_config)

    assert not old_image.exists()
    assert (
        deployment._cache_destination(cache_dir, source).read_bytes()
        == source.read_bytes()
    )


def test_enroot_cache_keys_same_basename_sources_by_content(tmp_path: Path) -> None:
    first = tmp_path / "first" / "image.sqsh"
    second = tmp_path / "second" / "image.sqsh"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    cache_dir = tmp_path / "cache"

    first_destination = SlurmEnrootDeployment._cache_destination(cache_dir, first)
    second_destination = SlurmEnrootDeployment._cache_destination(cache_dir, second)
    first.write_bytes(b"other")
    replacement_destination = SlurmEnrootDeployment._cache_destination(cache_dir, first)

    assert first_destination != second_destination
    assert replacement_destination != first_destination


def test_enroot_cache_reclaims_abandoned_partial_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source" / "current.sqsh"
    source.parent.mkdir()
    source.write_bytes(b"new")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    abandoned = cache_dir / ".current.sqsh.dead.partial"
    abandoned.write_bytes(b"abandoned")
    deployment = _deployment(
        tmp_path,
        node_local_sqsh_cache_dir=str(cache_dir),
    )
    container = _container(deployment, gpu=None)
    deployment.container_set = SimpleNamespace(
        sim=[container],
        prometheus=container,
        runtime=None,
    )
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: str(source),
    )

    cache_config = deployment._node_local_cache_config()
    assert cache_config is not None
    deployment._stage_sqsh_images(*cache_config)

    assert not abandoned.exists()


def test_enroot_cache_evicts_stale_requested_image_before_other_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_a = tmp_path / "z-source" / "a.sqsh"
    source_b = tmp_path / "a-source" / "b.sqsh"
    source_a.parent.mkdir()
    source_b.parent.mkdir()
    source_a.write_bytes(b"aa")
    source_b.write_bytes(b"bb")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    stale_a = cache_dir / "a-stale.sqsh"
    stale_a.write_bytes(b"12345678")
    deployment = _deployment(tmp_path, node_local_sqsh_cache_dir=str(cache_dir))
    deployment.context.cfg.wizard.node_local_sqsh_cache_max_gib = 8 / 1024**3
    container_a = _container(deployment, gpu=None)
    container_a.service_config.image = "a"
    container_b = _container(deployment, gpu=None)
    container_b.service_config.image = "b"
    deployment.container_set = SimpleNamespace(
        sim=[container_a, container_b],
        prometheus=container_a,
        runtime=None,
    )
    sources = {"a": str(source_a), "b": str(source_b)}
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: sources[image],
    )

    cache_config = deployment._node_local_cache_config()
    assert cache_config is not None
    deployment._stage_sqsh_images(*cache_config)

    assert not stale_a.exists()
    assert len(list(cache_dir.glob("*.sqsh"))) == 2


def test_enroot_direct_squash_creates_mount_destinations_with_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _deployment(tmp_path)
    container = _container(deployment, gpu=None)
    container.volumes = [
        VolumeMount("/data", "/mnt/data", "ro"),
        VolumeMount("/proc", "/host/proc", "ro"),
        VolumeMount("/sys", "/host/sys", "ro"),
        VolumeMount("/", "/rootfs", "ro"),
    ]
    monkeypatch.setattr(
        "alpasim_wizard.deployment.slurm.ensure_sqsh_path",
        lambda image, caches: "/cache/driver-image.sqsh",
    )

    command = deployment._to_enroot_run(container, RunMode.ONESHOT)

    config_path = tmp_path / "enroot-configs" / "driver-0.sh"
    assert f"--conf={config_path}" in command
    assert " --rw " in command
    assert "/data:/mnt/data:none:x-create=auto,bind,ro" in command
    assert "/proc:/host/proc" not in command
    assert "/sys:/host/sys" not in command
    assert "/:/rootfs" not in command
    assert config_path.read_text() == (
        "hooks() {\n"
        '    mkdir -p -- "${ENROOT_ROOTFS}"/host/proc\n'
        "    printf '%s\\n' '/proc /host/proc none rbind,ro' "
        '>> "${ENROOT_MOUNTS}"\n'
        '    mkdir -p -- "${ENROOT_ROOTFS}"/host/sys\n'
        "    printf '%s\\n' '/sys /host/sys none rbind,ro' "
        '>> "${ENROOT_MOUNTS}"\n'
        '    mkdir -p -- "${ENROOT_ROOTFS}"/rootfs\n'
        "    printf '%s\\n' '/ /rootfs none rbind,ro' "
        '>> "${ENROOT_MOUNTS}"\n'
        "}\n"
    )
