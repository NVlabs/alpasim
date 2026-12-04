# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Test port assignment logic with availability checking."""

import errno
import json
import multiprocessing
import os
import select
import signal
import socket
import subprocess
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from unittest.mock import MagicMock, call, patch

from alpasim_wizard.context import _bind_tcp_port, _claim_port, create_port_assigner
from alpasim_wizard.schema import RunMethod, RunMode

_PROCESS_TIMEOUT = 30


def _python_child(entry: Callable[..., None], *args: int | Path) -> list[str]:
    return [
        sys.executable,
        "-c",
        "import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])",
        __file__,
        entry.__name__,
        *map(str, args),
    ]


def _start_and_fail(runtime_port: str, log_dir: str) -> None:
    from alpasim_wizard import __main__ as wizard_entry
    from alpasim_wizard import context as wizard_context

    port = int(runtime_port)
    cfg = SimpleNamespace(
        wizard=SimpleNamespace(
            log_dir=log_dir,
            run_method=RunMethod.SLURM,
            run_mode=RunMode.SERVER,
            run_sim_services=["runtime"],
            slurm_job_id=123,
            dry_run=False,
            enable_mps=False,
            runtime_server_port=port,
            baseport=port,
            prometheus=SimpleNamespace(start_prometheus=True, file_sd_dir=None),
        ),
        runtime=SimpleNamespace(nr_workers=1),
        ego_hoods=SimpleNamespace(carlines=None),
    )
    ports: list[int] = []
    startup_failure = RuntimeError("test startup failure before services")

    def fail_before_services(wizard):
        telemetry = wizard.context.telemetry_ports
        ports.extend(
            [port, *telemetry.workers, *telemetry.prometheus_service_ports().values()]
        )
        with ExitStack() as contender:
            assert all(not _claim_port(value, contender) for value in ports)
        raise startup_failure

    with (
        patch.multiple(
            wizard_entry,
            validate_config=lambda _: None,
            update_scene_config=lambda _: None,
        ),
        patch.multiple(
            wizard_context,
            discover_gpu_allocation=lambda _: (),
            fetch_scenes=lambda _: (SimpleNamespace(accepted_scenes=[]), {}),
        ),
        patch.object(wizard_entry.AlpasimWizard, "cast", fail_before_services),
    ):
        try:
            wizard_entry.run_wizard(cfg)
        except RuntimeError as error:
            if error is startup_failure:
                # Process exit would also release the sockets and could hide broken cleanup.
                with ExitStack() as contender:
                    assert all(
                        _claim_port(value, contender) for value in ports
                    ), "startup failure left ports claimed before process exit"
                print(json.dumps(ports), flush=True)
            raise


def test_reclaims_ports_after_wizard_startup_failure(
    tmp_path: Path, unused_tcp_port: int
) -> None:
    result = subprocess.run(
        _python_child(_start_and_fail, unused_tcp_port, tmp_path),
        capture_output=True,
        text=True,
        timeout=_PROCESS_TIMEOUT,
    )
    assert result.returncode == 1
    assert "test startup failure before services" in result.stderr, result.stderr
    assert result.stdout, result.stderr
    ports = json.loads(result.stdout)
    assert len(ports) > 1 and unused_tcp_port in ports
    with ExitStack() as claims:
        assert all(_claim_port(port, claims) for port in ports)


def _hold_claims_with_children(*ports: str) -> None:
    with ExitStack() as claims:
        assert all(_claim_port(int(port), claims) for port in ports)
        service = subprocess.Popen(
            [sys.executable, "-c", "import signal; signal.pause()"]
        )
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            worker_pid = pool.submit(os.getpid).result(timeout=_PROCESS_TIMEOUT)
            pool.submit(signal.pause)
            print(f"ready {service.pid} {worker_pid}", flush=True)
            signal.pause()


def test_reclaims_ports_after_killing_launcher_with_live_children(
    unused_tcp_port_factory: Callable[[], int],
) -> None:
    ports = [unused_tcp_port_factory(), unused_tcp_port_factory()]
    with subprocess.Popen(
        _python_child(_hold_claims_with_children, *ports),
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as launcher:
        try:
            assert launcher.stdout is not None
            ready, _, _ = select.select([launcher.stdout], [], [], _PROCESS_TIMEOUT)
            assert ready, "launcher did not report both children ready"
            status, service_pid, worker_pid = launcher.stdout.readline().split()
            assert status == "ready"
            with ExitStack() as contender:
                assert all(not _claim_port(port, contender) for port in ports)

            launcher.kill()
            assert launcher.wait(timeout=_PROCESS_TIMEOUT) == -signal.SIGKILL
            for pid in (service_pid, worker_pid):
                stat = Path(f"/proc/{pid}/stat").read_text()
                assert stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")
            with ExitStack() as contender:
                assert all(
                    _claim_port(port, contender) for port in ports
                ), f"live children retained ports {ports}"
        finally:
            with suppress(ProcessLookupError):
                os.killpg(launcher.pid, signal.SIGKILL)
            launcher.wait(timeout=_PROCESS_TIMEOUT)


class TestPortAssignment(unittest.TestCase):
    """Test the port assignment functionality."""

    def test_claim_reuses_a_recently_closed_port_and_refuses_live_binds(self) -> None:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            listener.listen()
            with ExitStack() as claims:
                self.assertFalse(_claim_port(port, claims))

            with socket.create_connection(listener.getsockname(), timeout=2) as client:
                with closing(listener.accept()[0]) as peer:
                    peer.settimeout(2)
                    peer.shutdown(socket.SHUT_WR)
                    self.assertEqual(client.recv(1), b"")
                    client.shutdown(socket.SHUT_WR)
                    self.assertEqual(peer.recv(1), b"")

        with ExitStack() as claims:
            self.assertTrue(_claim_port(port, claims))

        with socket.socket() as bound, ExitStack() as claims:
            bound.bind(("127.0.0.1", 0))
            self.assertFalse(_claim_port(bound.getsockname()[1], claims))

    def test_bind_probe_falls_back_to_ipv4_when_ipv6_is_unavailable(self) -> None:
        ipv4_socket = MagicMock()
        with patch(
            "alpasim_wizard.context.socket.socket",
            side_effect=[OSError(errno.EAFNOSUPPORT, "IPv6 unavailable"), ipv4_socket],
        ) as socket_factory:
            _bind_tcp_port(30000)

        self.assertEqual(
            socket_factory.call_args_list,
            [
                call(socket.AF_INET6, socket.SOCK_STREAM),
                call(socket.AF_INET, socket.SOCK_STREAM),
            ],
        )
        ipv4_socket.__enter__.return_value.bind.assert_called_once_with(
            ("0.0.0.0", 30000)
        )

    def test_two_launchers_claim_different_ports_before_either_service_binds(
        self,
    ) -> None:
        with ExitStack() as claims:
            port = next(create_port_assigner(30000, claims=claims))
            with ExitStack() as other_claims:
                self.assertGreater(
                    next(create_port_assigner(port, claims=other_claims)), port
                )
        with ExitStack() as claims:
            self.assertEqual(next(create_port_assigner(port, claims=claims)), port)

    def test_requeued_launcher_skips_old_bound_socket_after_claim_release(self) -> None:
        with socket.socket() as old_process:
            with ExitStack() as claims:
                port = next(create_port_assigner(30000, claims=claims))
                old_process.bind(("0.0.0.0", port))
            with ExitStack() as claims:
                self.assertGreater(
                    next(create_port_assigner(port, claims=claims)), port
                )

    def test_non_slurm_probe_does_not_require_bind_permission(self) -> None:
        with patch("alpasim_wizard.context.socket.socket") as socket_factory:
            probe = socket_factory.return_value.__enter__.return_value
            probe.bind.side_effect = PermissionError(errno.EACCES, "Permission denied")
            probe.connect_ex.return_value = errno.ECONNREFUSED

            self.assertEqual(next(create_port_assigner(80)), 80)

        socket_factory.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM)
        probe.connect_ex.assert_called_once_with(("localhost", 80))
        probe.bind.assert_not_called()

    def test_basic_port_assignment(self) -> None:
        """Test that ports are assigned starting from baseport."""
        baseport = 30000
        port_iter = create_port_assigner(baseport)

        # Get first few ports
        ports = [next(port_iter) for _ in range(5)]

        # Should start from baseport or higher
        self.assertGreaterEqual(ports[0], baseport)

        # Should be sequential (assuming no ports are occupied)
        for i in range(1, len(ports)):
            self.assertGreater(ports[i], ports[i - 1])

    def test_skip_occupied_port(self) -> None:
        """Test that occupied ports are skipped."""
        baseport = 31000

        # Create a server socket to occupy a port
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            # Bind to baseport + 1 to simulate an occupied port
            server_socket.bind(("localhost", baseport + 1))
            server_socket.listen(1)

            # Create port assigner
            port_iter = create_port_assigner(baseport)

            # Get first three ports
            port1 = next(port_iter)
            port2 = next(port_iter)
            port3 = next(port_iter)

            # First port should be baseport (assuming it's free)
            self.assertEqual(port1, baseport)

            # Second port should skip baseport + 1 (occupied)
            self.assertEqual(port2, baseport + 2)

            # Third port should be baseport + 3
            self.assertEqual(port3, baseport + 3)

        finally:
            server_socket.close()

    def test_find_first_available_when_baseport_occupied(self) -> None:
        """Test finding first available port when baseport is occupied."""
        baseport = 32000

        # Occupy the baseport
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            server_socket.bind(("localhost", baseport))
            server_socket.listen(1)

            # Create port assigner
            port_iter = create_port_assigner(baseport)

            # First port should be baseport + 1
            first_port = next(port_iter)
            self.assertEqual(first_port, baseport + 1)

        finally:
            server_socket.close()

    def test_max_ports_limit_claims_only_assigned_ports(self) -> None:
        with (
            patch(
                "alpasim_wizard.context._claim_port", return_value=True
            ) as claim_port,
            ExitStack() as claims,
        ):
            port_iter = create_port_assigner(33000, claims=claims)
            ports = [next(port_iter) for _ in range(1000)]

            with self.assertRaisesRegex(AssertionError, "1000 different port numbers"):
                next(port_iter)

            self.assertEqual(ports, list(range(33000, 34000)))
            self.assertEqual(
                claim_port.call_args_list, [call(port, claims) for port in ports]
            )

    def test_multiple_occupied_ports(self) -> None:
        """Test behavior with multiple occupied ports."""
        baseport = 29000
        occupied_offsets = [0, 2, 4]  # Occupy baseport, baseport+2, baseport+4

        server_sockets = []
        try:
            # Create server sockets for occupied ports
            for offset in occupied_offsets:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("localhost", baseport + offset))
                sock.listen(1)
                server_sockets.append(sock)

            # Create port assigner
            port_iter = create_port_assigner(baseport)

            # Get first few ports
            ports = [next(port_iter) for _ in range(5)]

            # Should skip occupied ports
            expected_ports = [
                baseport + 1,  # Skip baseport (occupied)
                baseport + 3,  # Skip baseport+2 (occupied)
                baseport + 5,  # Skip baseport+4 (occupied)
                baseport + 6,
                baseport + 7,
            ]

            self.assertEqual(ports, expected_ports)

        finally:
            for sock in server_sockets:
                sock.close()


if __name__ == "__main__":
    unittest.main()
