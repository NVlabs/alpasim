# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Launch supervised Cosmos3 Sim-Auto renderer replicas on one node."""

import argparse
import os
import signal
import subprocess
import tempfile
import time
from contextlib import suppress
from pathlib import Path


def _worker_env(slots: list[int] | None, replica: int) -> dict[str, str]:
    """Select a replica's GPU from the allocation's visible devices."""
    env = os.environ.copy()
    if slots is None:
        return env
    visible = env.get("CUDA_VISIBLE_DEVICES")
    slot = slots[replica % len(slots)]
    if visible is None:
        env["CUDA_VISIBLE_DEVICES"] = str(slot)
    else:
        devices = visible.split(",") if visible else []
        if slot >= len(devices):
            raise ValueError(
                f"GPU slot {slot} is outside CUDA_VISIBLE_DEVICES={visible!r}"
            )
        env["CUDA_VISIBLE_DEVICES"] = devices[slot]
    return env


def main() -> int:
    """Start generator/Ludus pairs and stop the group on a signal or child exit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", type=int, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", choices=("480p", "720p"), default="480p")
    parser.add_argument("--cadence", choices=("native", "requery"), default="native")
    parser.add_argument("--generator-gpus", type=int, nargs="+")
    parser.add_argument("--ludus-gpus", type=int, nargs="+")
    args = parser.parse_args()

    ports = args.ports
    if len(set(ports)) != len(ports) or any(not 0 < port < 65536 for port in ports):
        parser.error("renderer ports must be distinct and between 1 and 65535")
    if not args.checkpoint.is_dir():
        parser.error(f"checkpoint directory does not exist: {args.checkpoint}")
    if any(gpu < 0 for gpu in (args.generator_gpus or []) + (args.ludus_gpus or [])):
        parser.error("GPU slots must be nonnegative")
    try:
        placements = [
            (_worker_env(args.generator_gpus, i), _worker_env(args.ludus_gpus, i))
            for i in range(len(ports))
        ]
    except ValueError as error:
        parser.error(str(error))

    stopping = 0

    def stop(signum, _frame):
        """Let the supervision loop terminate all child process groups."""
        nonlocal stopping
        stopping = signum

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    workers: list[tuple[str, subprocess.Popen]] = []
    with tempfile.TemporaryDirectory(prefix="sim-auto-", dir="/tmp") as socket_dir:
        sockets = Path(socket_dir)
        try:
            for i, (port, (generator_env, ludus_env)) in enumerate(
                zip(ports, placements, strict=True)
            ):
                if stopping:
                    break
                output = args.output_dir / str(port)
                output.mkdir(parents=True, exist_ok=True)
                endpoint = f"unix:{sockets / str(i)}"
                generator_env.update(COSMOS_TRAINING="0", COSMOS_INTERNAL="0")
                # Each renderer owns one GPU, even inside a distributed policy job.
                for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
                    generator_env.pop(key, None)
                commands = [
                    (
                        "ludus",
                        [
                            "/opt/ludus/bin/python",
                            "-m",
                            "cosmos3_sim_auto.ludus_server",
                            "--listen",
                            endpoint,
                            "--resolution",
                            args.resolution,
                        ],
                        ludus_env,
                    ),
                    (
                        "cosmos",
                        [
                            "/opt/cosmos/bin/python",
                            "-m",
                            "cosmos3_sim_auto.server",
                            "--checkpoint",
                            str(args.checkpoint),
                            "--control-endpoint",
                            endpoint,
                            "--port",
                            str(port),
                            "--output-dir",
                            str(output),
                            "--resolution",
                            args.resolution,
                            "--cadence",
                            args.cadence,
                        ],
                        generator_env,
                    ),
                ]
                for name, command, env in commands:
                    log_path = output / f"{name}.log"
                    print(
                        f"Starting {name} for renderer {port}; log {log_path}",
                        flush=True,
                    )
                    with log_path.open("ab") as log:
                        process = subprocess.Popen(
                            command,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    workers.append((f"{name} on renderer {port} ({log_path})", process))

            while not stopping:
                for name, process in workers:
                    if (code := process.poll()) is not None:
                        print(
                            f"{name} exited unexpectedly with status {code}", flush=True
                        )
                        return 1
                time.sleep(0.2)
            return 128 + stopping
        finally:
            for _, process in workers:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
            deadline = time.monotonic() + 10
            for _, process in workers:
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=max(0, deadline - time.monotonic()))
            for _, process in workers:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
