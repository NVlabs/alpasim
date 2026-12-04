# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Context management for AlpasimWizard."""

from __future__ import annotations

import errno
import logging
import os
import posixpath
import socket
import subprocess
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, cast
from weakref import WeakSet

from alpasim_utils.types import ClipDataSource, Scene

from .ego_hoods import generate_ego_hood_banks
from .scenes import (
    SceneMaterialization,
    USDZManager,
    materialize_scene_selection,
    resolve_scene_groups,
)
from .scenes.sceneset import scan_local_usdz_directory
from .schema import AlpasimConfig, ContainerConfig, RunMethod, RunMode

logger = logging.getLogger(__name__)

_SCENE_SERVICE_NAMES = ("renderer", "physics", "trafficsim", "runtime")


def _split_volume_spec(volume: str) -> tuple[str, str, str | None]:
    parts = volume.split(":", maxsplit=2)
    if len(parts) < 2:
        raise ValueError(f"Invalid service volume mount: {volume!r}")
    container = str(PurePosixPath(posixpath.normpath(parts[1])))
    options = parts[2] if len(parts) == 3 else None
    return parts[0], container, options


def _container_mounts_overlap(first: str, second: str) -> bool:
    first_path = PurePosixPath(first)
    second_path = PurePosixPath(second)
    return first_path.is_relative_to(second_path) or second_path.is_relative_to(
        first_path
    )


def _is_read_only(options: str | None) -> bool:
    return options is not None and "ro" in options.split(",")


def _mount_external_scene_artifacts(
    cfg: AlpasimConfig,
    manager: USDZManager,
    uuids: list[str],
) -> list[str]:
    """Expose selected USDZ symlink targets to scene-consuming services."""
    reeval_container_cache = "/mnt/nre-data"
    external_mounts_by_container_cache = {
        reeval_container_cache: manager.external_artifact_mounts(
            uuids,
            reeval_container_cache,
        )
    }
    scene_cache = os.path.abspath(str(cfg.scenes.scene_cache))
    services_config = getattr(cfg, "services", None)
    if services_config is None:
        return [
            f"{host}:{container}:ro"
            for host, container in external_mounts_by_container_cache[
                reeval_container_cache
            ]
        ]

    services_by_container_cache: dict[str, list[ContainerConfig]] = {}
    for service_name in _SCENE_SERVICE_NAMES:
        service = getattr(services_config, service_name)
        if service is None:
            continue
        container_caches = {
            container
            for volume in service.volumes
            for host, container, _ in [_split_volume_spec(volume)]
            if os.path.abspath(host) == scene_cache
        }
        if len(container_caches) > 1:
            raise ValueError(
                f"Service {service_name!r} mounts the scene cache more than once: "
                f"{sorted(container_caches)}"
            )
        for container_cache in container_caches:
            services_by_container_cache.setdefault(container_cache, []).append(service)

    for container_cache, services in services_by_container_cache.items():
        if container_cache not in external_mounts_by_container_cache:
            external_mounts_by_container_cache[container_cache] = (
                manager.external_artifact_mounts(uuids, container_cache)
            )
        external_mounts = external_mounts_by_container_cache[container_cache]
        for service in services:
            existing_mounts = [_split_volume_spec(volume) for volume in service.volumes]
            for host, container in external_mounts:
                for existing_host, existing_container, options in existing_mounts:
                    if existing_container == container:
                        if Path(existing_host).resolve() != Path(host).resolve():
                            raise ValueError(
                                "USDZ symlink target mount conflicts with an existing "
                                f"service mount at {container}: {existing_host} versus "
                                f"{host}"
                            )
                        if not _is_read_only(options):
                            raise ValueError(
                                "Existing USDZ symlink target mount must be read-only: "
                                f"{existing_host}:{existing_container}"
                            )
                        break
                    if _container_mounts_overlap(existing_container, container):
                        raise ValueError(
                            "USDZ symlink target mount overlaps an existing service "
                            f"mount: {existing_container} and {container}"
                        )
                else:
                    service.volumes.append(f"{host}:{container}:ro")
                    existing_mounts.append((host, container, "ro"))
                    logger.info(
                        "Mounted external USDZ directory read-only: %s -> %s",
                        host,
                        container,
                    )

    return [
        f"{host}:{container}:ro"
        for host, container in external_mounts_by_container_cache[
            reeval_container_cache
        ]
    ]


def fetch_scenes(
    cfg: AlpasimConfig,
) -> tuple[SceneMaterialization, dict[str, tuple[Scene, ...]]]:
    """Materialize config-feasible scenes and stage accepted artifacts once."""
    Path(cfg.scenes.scene_cache).mkdir(parents=True, exist_ok=True)
    manager = USDZManager.from_cfg(cfg.scenes)
    scenes, requested_groups = resolve_scene_groups(cfg.scenes, manager)
    simulation_config = cfg.runtime.simulation_config
    materialization = materialize_scene_selection(
        scenes,
        manager,
        force_gt_duration_us=int(simulation_config.force_gt_duration_us),
        n_sim_steps=int(simulation_config.n_sim_steps),
        control_timestep_us=int(simulation_config.control_timestep_us),
    )
    logger.info(
        "Scene materialization: requested=%d accepted=%d rejected=%d "
        "invalid_pct=%.2f%%",
        materialization.requested_count,
        materialization.accepted_count,
        materialization.rejected_count,
        materialization.invalid_percent,
    )
    logger.info(
        "Scene materialization rejections: insufficient_history=%d "
        "insufficient_horizon=%d",
        materialization.rejection_counts["insufficient_history"],
        materialization.rejection_counts["insufficient_horizon"],
    )
    logger.info(
        "Accepted scene population: sha256=%s",
        materialization.accepted_sha256,
    )
    if materialization.requested_count > 0 and materialization.accepted_count == 0:
        raise ValueError(
            "All selected scenes are invalid for the simulation timing config: "
            f"requested={materialization.requested_count}, "
            f"rejections={materialization.rejection_counts}"
        )

    accepted_scene_keys = {scene.scene_key for scene in materialization.accepted_scenes}
    accepted_groups = {
        name: tuple(scene for scene in group if scene.scene_key in accepted_scene_keys)
        for name, group in requested_groups.items()
    }
    for name, group in accepted_groups.items():
        if not group:
            raise ValueError(f"Scene suite group {name!r} has no valid scenes")

    cfg.scenes.external_artifact_mounts = []

    # Create sceneset directory if not using local USDZ directory
    if cfg.scenes.local_usdz_dir is not None:
        sceneset_dir_abs_path = os.path.abspath(str(cfg.scenes.local_usdz_dir))
        sceneset_dir_relative_path = "."
        # Note: for local USDZ directories, override the scene cache directory for proper mounting
        cfg.scenes.scene_cache = sceneset_dir_abs_path
        logger.info(
            f"Using local files--overriding scene_cache to: {sceneset_dir_abs_path}"
        )
    else:
        accepted_uuids = sorted(
            {
                cast(ClipDataSource, scene.source).usdz_uuid
                for scene in materialization.accepted_scenes
            }
        )
        sceneset_dir_abs_path = manager.create_sceneset_directory(accepted_uuids)
        sceneset_dir_relative_path = str(
            Path(sceneset_dir_abs_path).relative_to(cfg.scenes.scene_cache)
        )
        logger.info(f"Relative sceneset path: {sceneset_dir_relative_path}")
        cfg.scenes.external_artifact_mounts = _mount_external_scene_artifacts(
            cfg,
            manager,
            accepted_uuids,
        )

    cfg.scenes.sceneset_path = sceneset_dir_relative_path
    return materialization, accepted_groups


def detect_gpus() -> int:
    """Detect number of GPUs on the system."""
    try:
        num_gpus = int(
            subprocess.check_output(
                "nvidia-smi -i 0 --query-gpu=count --format=csv,noheader",
                shell=True,
            )
        )
        logger.debug(f"Found {num_gpus} GPUs on system.")
    except subprocess.CalledProcessError as exc:
        logger.warning(
            f"Failed to determine GPU count via 'nvidia-smi' (code {exc.returncode}). "
            "Defaulting to 0 GPUs."
        )
        return 0
    return num_gpus


def discover_gpu_allocation(run_method: RunMethod) -> tuple[int, ...]:
    """Return the ordered devices available to this Wizard invocation."""
    if run_method.is_slurm:
        if run_method is RunMethod.SLURM_ENROOT:
            # Direct Enroot selects UUIDs from the full job pool. A constrained
            # step's GPU mask can omit devices after cgroup renumbering.
            # salloc jobs set no SLURM_JOB_GPUS; their step must then hold the
            # whole pool, which the length check below enforces.
            devices = os.environ.get("SLURM_JOB_GPUS") or os.environ["SLURM_STEP_GPUS"]
        else:
            devices = os.environ.get("SLURM_STEP_GPUS") or os.environ["SLURM_JOB_GPUS"]
        allocation = tuple(int(device) for device in devices.split(","))
        if run_method is RunMethod.SLURM_ENROOT and len(allocation) != int(
            os.environ["SLURM_GPUS_ON_NODE"]
        ):
            raise RuntimeError(
                "Direct Enroot Wizard requires the full job GPU allocation"
            )
    else:
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            raise RuntimeError(
                "CUDA_VISIBLE_DEVICES cannot select GPUs for a local Wizard run; "
                "unset it and use services.*.gpus with host device slots"
            )
        allocation = tuple(range(detect_gpus()))

    logger.info("GPUs available to Wizard: %s", allocation)
    return allocation


def setup_directories(cfg: AlpasimConfig) -> None:
    """Create necessary directories and symlinks."""
    log_dir = Path(cfg.wizard.log_dir)

    logger.debug(f"Creating log directory at path: {log_dir}")

    # Create subdirectories
    for subdir in (
        "rollouts",
        "txt-logs",
        "controller",
        "prometheus",
    ):
        subdir_path = log_dir / subdir
        subdir_path.mkdir(parents=True, exist_ok=True, mode=0o777)
        os.chmod(subdir_path, 0o777)


@dataclass
class TelemetryPorts:
    """Ports allocated together for telemetry services."""

    workers: tuple[int, ...]
    prometheus: int
    node_exporter: int
    process_exporter: int
    dcgm_exporter: int

    def prometheus_service_ports(self) -> dict[str, int]:
        return {
            "prometheus": self.prometheus,
            "node_exporter": self.node_exporter,
            "process_exporter": self.process_exporter,
            "dcgm_exporter": self.dcgm_exporter,
        }

    def runtime_worker_ports(self) -> dict[str, int]:
        return {f"runtime_worker_{idx}": port for idx, port in enumerate(self.workers)}


def fixed_runtime_port(cfg: AlpasimConfig) -> int | None:
    """Return the configured port for an enabled runtime server."""
    if cfg.wizard.run_mode == RunMode.SERVER and "runtime" in (
        cfg.wizard.run_sim_services or []
    ):
        return cfg.wizard.runtime_server_port
    return None


@dataclass
class WizardContext:
    """Unified context for all wizard operations.

    Combines configuration access with runtime state,
    eliminating the need for a separate GlobalContext.
    """

    cfg: AlpasimConfig
    port_assigner: Iterator[int]
    telemetry_ports: TelemetryPorts
    gpu_allocation: tuple[int, ...]

    # Expensive operations (only loaded when needed for actual execution)
    scene_list: list[Scene] = field(default_factory=list)
    scene_materialization: SceneMaterialization | None = None
    scene_groups: dict[str, tuple[Scene, ...]] = field(default_factory=dict)

    def resolve_gpu_slot(self, slot: int) -> int:
        """Resolve an allocation-relative topology slot to a device ID."""
        if not 0 <= slot < len(self.gpu_allocation):
            raise RuntimeError(
                f"GPU slot {slot} is outside the Wizard's "
                f"{len(self.gpu_allocation)}-GPU allocation"
            )
        return self.gpu_allocation[slot]

    @property
    def all_services_to_run(self) -> list[str]:
        """Get all services that should be run."""
        return list(self.cfg.wizard.run_sim_services or [])

    @staticmethod
    def create(cfg: AlpasimConfig, stack: ExitStack) -> WizardContext:
        """Build context."""

        gpu_allocation = discover_gpu_allocation(cfg.wizard.run_method)
        claims = (
            stack if cfg.wizard.run_method.is_slurm and not cfg.wizard.dry_run else None
        )
        runtime_port = fixed_runtime_port(cfg)
        if claims is not None and runtime_port is not None:
            if not _claim_port(runtime_port, claims):
                raise RuntimeError(
                    f"Wizard could not claim requested runtime TCP port {runtime_port} "
                    f"(Slurm job {cfg.wizard.slurm_job_id}, pid {os.getpid()})"
                )
        scene_materialization, scene_groups = fetch_scenes(cfg)
        nr_workers = int(cfg.runtime.nr_workers)
        runtime_started = "runtime" in (cfg.wizard.run_sim_services or [])
        port_assigner = create_port_assigner(
            cfg.wizard.baseport,
            claims=claims,
            claim_ports=(runtime_started,) * nr_workers
            + (cfg.wizard.prometheus.start_prometheus,),
            reserved_port=runtime_port if claims is not None else None,
        )
        # Keep numbers for disabled telemetry slots so config rendering stays consistent.
        telemetry_ports = TelemetryPorts(
            workers=tuple(next(port_assigner) for _ in range(nr_workers)),
            prometheus=next(port_assigner),
            node_exporter=next(port_assigner),
            process_exporter=next(port_assigner),
            dcgm_exporter=next(port_assigner),
        )
        context = WizardContext(
            cfg=cfg,
            port_assigner=port_assigner,
            telemetry_ports=telemetry_ports,
            gpu_allocation=gpu_allocation,
            scene_list=list(scene_materialization.accepted_scenes),
            scene_materialization=scene_materialization,
            scene_groups=scene_groups,
        )
        if cfg.wizard.prometheus.start_prometheus:
            logger.info(
                "Prometheus UI: http://localhost:%d",
                telemetry_ports.prometheus,
            )
        logger.info(
            "Prometheus file-SD dir: %s",
            cfg.wizard.prometheus.file_sd_dir,
        )
        setup_directories(cfg)
        if cfg.ego_hoods.carlines is not None:
            generate_ego_hood_banks(
                list(cfg.ego_hoods.transforms),
                cfg.ego_hoods.carlines,
                cfg.ego_hoods.banks,
                _usdz_paths(cfg, slurm_array_task_scenes(context.scene_list)),
                os.path.join(cfg.wizard.log_dir, "ego_mask_overrides.yaml"),
            )

        return context


def slurm_array_task_scenes(scenes: list[Scene]) -> list[Scene]:
    """The scenes this Slurm array task runs: all scenes, sorted, dealt round-robin to the tasks."""
    task_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 0))
    if task_count <= 1:
        return scenes
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) - int(
        os.environ.get("SLURM_ARRAY_TASK_MIN", 0)
    )
    ordered = sorted(
        scenes,
        key=lambda scene: (
            cast(ClipDataSource, scene.source).clip_id,
            scene.policy_start_us == "AUTO",
            0 if scene.policy_start_us == "AUTO" else scene.policy_start_us,
        ),
    )
    return ordered[task::task_count]


def _usdz_paths(cfg: AlpasimConfig, scenes: list[Scene]) -> dict[str, str]:
    """Clip ID -> local USDZ path for the accepted scenes (after fetch_scenes staged them)."""
    uuids = {
        cast(ClipDataSource, s.source).clip_id: cast(ClipDataSource, s.source).usdz_uuid
        for s in scenes
    }
    if cfg.scenes.local_usdz_dir is not None:
        catalog = scan_local_usdz_directory(cfg.scenes.local_usdz_dir)
        path = dict(zip(catalog["uuid"].to_list(), catalog["path"].to_list()))
        return {clip: path[uuid] for clip, uuid in uuids.items()}
    return {
        clip: os.path.join(
            cfg.scenes.scene_cache, USDZManager.ALL_USDZ_DIR_NAME, f"{uuid}.usdz"
        )
        for clip, uuid in uuids.items()
    }


def _is_port_open(port: int) -> bool:
    """Check if a port is available (not in use)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) != 0


def _bind_tcp_port(port: int) -> None:
    """Probe the wildcard address, including IPv4 on a dual-stack host."""
    # The probe misses reusable sockets before listen(). Wizard claims cover that window.
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("::", port))
            return
    except OSError as exc:
        if exc.errno not in (
            errno.EAFNOSUPPORT,
            errno.EPROTONOSUPPORT,
            errno.EADDRNOTAVAIL,
        ):
            raise
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("0.0.0.0", port))


_port_claim_sockets: WeakSet[socket.socket] = WeakSet()


def _close_inherited_port_claims() -> None:
    # Only the launcher owns the claims. Forked workers can outlive it.
    for claim in _port_claim_sockets:
        with suppress(OSError):
            claim.close()
    _port_claim_sockets.clear()


os.register_at_fork(after_in_child=_close_inherited_port_claims)


def _claim_port(port: int, claims: ExitStack) -> bool:
    with ExitStack() as candidate:
        try:
            claim = candidate.enter_context(
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            )
            # Register the socket before binding so a forked child can close its copy.
            _port_claim_sockets.add(claim)
            # The abstract socket coordinates Wizards while leaving the TCP port free.
            claim.bind(f"\0alpasim-wizard-tcp-{port}")
            _bind_tcp_port(port)
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return False
            raise
        claims.enter_context(candidate.pop_all())
        return True


def create_port_assigner(
    baseport: int,
    *,
    claims: ExitStack | None = None,
    claim_ports: Iterable[bool] = (),
    reserved_port: int | None = None,
) -> Iterator[int]:
    """Yield available ports, holding claims only for enabled listener slots.

    Claim flags follow slot order. Later slots use claims when a stack is supplied.
    """
    max_ports = 1000
    claim_slots = iter(claim_ports)
    start = baseport
    for _ in range(max_ports):
        slot_claims = claims if next(claim_slots, True) else None
        stop = min(start + 1000, 65536)
        for port in range(start, stop):
            # A connection probe cannot see the fixed runtime port's claim.
            if port == reserved_port:
                continue
            available = (
                _is_port_open(port)
                if slot_claims is None
                else _claim_port(port, slot_claims)
            )
            if available:
                yield port
                start = port + 1
                break
        else:
            raise RuntimeError(
                f"Could not find an available port in range {start}-{stop - 1}"
            )

    raise AssertionError(
        f"Handed out {max_ports} different port numbers - something's fishy."
    )
