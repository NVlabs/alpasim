# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Configuration manager for unified config generation."""

from __future__ import annotations

import datetime
import errno
import hashlib
import json
import logging
import os
import socket
import uuid
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, cast

import polars as pl
from alpasim_utils.types import ClipDataSource, Scene
from alpasim_wizard.context import WizardContext, slurm_array_task_scenes
from alpasim_wizard.scenes.csv_utils import (
    SCENE_SUITE_COLUMNS,
    normalize_scene_suite_catalog,
)
from alpasim_wizard.scenes.scene_suite import scene_suite_id_from_csv_path
from alpasim_wizard.schema import AlpasimConfig, RunMode
from alpasim_wizard.telemetry.prometheus import generate_prometheus_configs
from omegaconf import OmegaConf

from .nav_coverage import check_recorded_navigation_coverage
from .services import ContainerDefinition, ContainerSet
from .utils import read_yaml, save_loadable_wizard_config, write_yaml

logger = logging.getLogger(__name__)

CORE_SERVICE_NAMES = (
    "driver",
    "renderer",
    "physics",
    "trafficsim",
    "controller",
    "frame_quality",
)


def _snapshot_scenario_rules(
    sources: list[str], scenes: list[Scene], log_dir: Path
) -> Path:
    """Pin one combined registry in the run directory shared by runtime and reeval."""
    pins = {
        scene.source.usdz_uuid
        for scene in scenes
        if isinstance(scene.source, ClipDataSource)
    }
    files = {}
    for source in sources:
        for path in Path(source).iterdir():
            if path.suffix == ".json" and path.stem in pins:
                if path.name in files:
                    raise ValueError(
                        f"Duplicate scenario-rule artifact {path.name} in {source}"
                    )
                files[path.name] = path.read_bytes()
    digest = hashlib.sha256()
    for name, content in sorted(files.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
    target = log_dir / "scenario_rules" / digest.hexdigest()
    if not target.is_dir():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            snapshot = Path(tmp) / "annotations"
            snapshot.mkdir()
            for name, content in files.items():
                (snapshot / name).write_bytes(content)
            try:
                snapshot.rename(target)
            except OSError as exc:
                if (
                    exc.errno not in (errno.EEXIST, errno.ENOTEMPTY)
                    or not target.is_dir()
                ):
                    raise
    return target.relative_to(log_dir)


class ConfigurationManager:
    """Manages all configuration generation and writing."""

    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self._central_file_sd_path: Path | None = None

    def generate_all(self, container_set: ContainerSet, context: WizardContext) -> None:
        """Generate all required configurations.

        Args:
            container_set: ContainerSet with all services
            context: WizardContext containing configuration and artifacts
        """
        logger.info("Generating all configurations...")

        cfg = context.cfg
        run_metadata = self._load_or_create_run_metadata(cfg)
        self._write_config("run_metadata.yaml", run_metadata)

        # Generate each configuration
        self._generate_runtime_config(cfg, context)

        # Get sim containers from service_manager for network config
        sim_containers = container_set.sim
        self._generate_network_config(sim_containers, cfg)
        self._generate_runtime_server_config(container_set, cfg)

        self._generate_trafficsim_config(cfg)
        self._generate_eval_config(cfg, context.scene_list)
        self._central_file_sd_path = generate_prometheus_configs(
            self.log_dir,
            run_metadata,
            context,
        )
        self._generate_driver_config(cfg)
        self._generate_controller_config(cfg)

        # Save wizard config
        self._save_wizard_config(cfg)
        self._write_scene_manifest(context)

        logger.info("Generated configuration files")

    def _generate_runtime_config(
        self,
        cfg: Any,
        context: WizardContext,
    ) -> str | None:
        """Generate runtime configuration."""
        runtime_config = OmegaConf.to_container(cfg.runtime, resolve=True)
        runtime_config = self._remove_none_values(runtime_config)
        assert isinstance(runtime_config, dict)

        sceneset_path = getattr(getattr(cfg, "scenes", None), "sceneset_path", None)
        if sceneset_path is not None:
            data_source_provider = runtime_config.get("data_source_provider")
            if (
                isinstance(data_source_provider, dict)
                and data_source_provider.get("kind") == "usdz"
                and isinstance(data_source_provider.get("usdz"), dict)
            ):
                data_source_provider["usdz"]["data_dir"] = (
                    "/mnt/nre-data"
                    if sceneset_path == "."
                    else f"/mnt/nre-data/{sceneset_path}"
                )

        # Write simulation params directly (was: fan out per scene)
        simulation_config = runtime_config.pop("simulation_config", {})
        check_recorded_navigation_coverage(
            simulation_config,
            {scene.source.source_id for scene in context.scene_list},
            list(cfg.services.runtime.volumes),
        )
        telemetry_ports = context.telemetry_ports
        prometheus_host = (
            "localhost"
            if cfg.wizard.debug_flags.use_localhost or cfg.wizard.run_method.is_slurm
            else "prometheus-0"
        )
        runtime_config["simulation_config"] = simulation_config
        runtime_config["prometheus"] = {
            "worker_ports": list(telemetry_ports.workers),
            "url": (
                f"http://{prometheus_host}:{telemetry_ports.prometheus}"
                if cfg.wizard.prometheus.start_prometheus
                else None
            ),
        }

        # The runtime cannot observe the renderer's launch flags (e.g. NRE
        # fixer/editing flags) over gRPC, so fingerprint the renderer service
        # spec and fold it into the force-GT frame cache key. Only needed when
        # caching is enabled; skipped if the user set the key explicitly
        # (non-null survives _remove_none_values above).
        cache_config = simulation_config.get("force_gt_frame_cache")
        if (
            isinstance(cache_config, dict)
            and cache_config.get("enabled")
            and "extra_key" not in cache_config
        ):
            cache_config["extra_key"] = self._renderer_cache_fingerprint(cfg)

        runtime_config["scenes"] = [
            {
                "source": self._serialize_data_source(scene.source),
                "policy_start_us": scene.policy_start_us,
            }
            for scene in slurm_array_task_scenes(context.scene_list)
        ]

        task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        filename = f"generated-user-config-{task_id}.yaml"
        self._write_config(filename, runtime_config)

        logger.debug(f"Generated runtime config: {filename}")
        return filename

    @staticmethod
    def _serialize_data_source(source: object) -> dict[str, str]:
        if isinstance(source, ClipDataSource):
            return {
                "clip_id": source.clip_id,
                "usdz_uuid": source.usdz_uuid,
            }
        raise TypeError(f"Unsupported data source: {type(source).__name__}")

    @staticmethod
    def _renderer_cache_fingerprint(cfg: Any) -> str:
        """Fingerprint the renderer launch spec for force-GT cache keying.

        Hashes the content-affecting parts of ``services.renderer`` (image,
        command, environments). Volumes/ports are excluded so per-run mounts and
        addresses do not spuriously bust the shared cache. Works with OmegaConf
        nodes, dataclasses, mappings, and namespaces.

        Raises ``ValueError`` when no local renderer service spec is available
        (e.g. the renderer runs via ``external_services``): its launch flags are
        unknown, so force-GT frame caching cannot be keyed safely.
        """
        services = getattr(cfg, "services", None)
        renderer = getattr(services, "renderer", None) if services is not None else None
        if renderer is None and isinstance(services, Mapping):
            renderer = services.get("renderer")
        if renderer is None:
            raise ValueError(
                "force_gt_frame_cache.enabled requires a local renderer "
                "service to fingerprint its launch spec, but none is configured "
                "(e.g. the renderer runs via external_services). Disable caching "
                "or set force_gt_frame_cache.extra_key manually."
            )

        def _field(name: str) -> Any:
            if isinstance(renderer, Mapping):
                value = renderer.get(name)
            else:
                value = getattr(renderer, name, None)
            if OmegaConf.is_config(value):
                value = OmegaConf.to_container(value, resolve=True)
            return value

        relevant = {
            field: _field(field) for field in ("image", "command", "environments")
        }
        canonical = json.dumps(relevant, sort_keys=True, default=str)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return f"renderer-{digest}"

    def _generate_network_config(
        self,
        service_containers: List[ContainerDefinition],
        cfg: AlpasimConfig,
    ) -> None:
        """Generate network configuration for service discovery.

        Args:
            service_containers: List of container definitions from which to extract addresses.
            cfg: AlpasimConfig containing wizard settings including external_services.
        """

        network_config: Dict[str, Any] = {
            "driver": {"endpoints": []},
            "physics": {"endpoints": []},
            "renderer": {"endpoints": []},
            "trafficsim": {"endpoints": []},
            "controller": {"endpoints": []},
            "frame_quality": {"endpoints": []},
        }

        for c in service_containers:
            for inst in c.service_instances:
                # A special configuration has been requested, where the renderer and
                # physics service exist in the same process/at the same port. This logical
                # branch handles that mapping.
                if c.name == "physics" and inst.service_config.image == "*renderer*":
                    logger.info("Mapping the physics service to renderer addresses")
                    renderer_containers = [
                        sc for sc in service_containers if sc.name == "renderer"
                    ]
                    if (len(renderer_containers) != 1) or (
                        len(renderer_containers[0].get_all_addresses()) != 1
                    ):
                        raise ValueError(
                            "Expected exactly one renderer container/address"
                        )
                    renderer_address = renderer_containers[0].get_all_addresses()[0]
                    if inst.address is None:
                        raise ValueError("Physics service must have an address defined")
                    inst.address.host = renderer_address.host
                    inst.address.port = renderer_address.port
                    logger.info("Mapped physics to renderer at %s", inst.address)

                elif inst.address is None:
                    continue

                network_service_name = c.name
                if network_service_name in network_config:
                    address = str(inst.address)
                    network_config[network_service_name]["endpoints"].append(
                        {"address": address, "managed": True}
                    )

        # Add external service addresses (for services running outside the deployment).
        # Unknown service names are routed into extra_services so plugin-owned
        # endpoints stay out of the core public schema.
        external_services_raw: Any = cfg.wizard.external_services
        if external_services_raw is not None and OmegaConf.is_config(
            external_services_raw
        ):
            external_services_raw = OmegaConf.to_container(
                external_services_raw,
                resolve=True,
            )
        if external_services_raw is not None:
            external_services = cast(dict[str, list[str]], external_services_raw)
            for service_name, addresses in external_services.items():
                if service_name not in CORE_SERVICE_NAMES:
                    raise ValueError(
                        f"Unknown external service {service_name!r}; expected one of "
                        f"{CORE_SERVICE_NAMES}"
                    )
                target = network_config[service_name]
                target["endpoints"].extend(
                    {"address": address, "managed": False} for address in addresses
                )
                logger.info("Added external %s addresses: %s", service_name, addresses)

        self._write_config("generated-network-config.yaml", network_config)
        logger.debug("Generated network config")

    def _generate_runtime_server_config(
        self,
        container_set: ContainerSet,
        cfg: AlpasimConfig,
    ) -> None:
        """Generate client-facing runtime daemon endpoint metadata.

        A wildcard runtime address means the runtime binds on the deployment
        node, so this process' hostname is used as the client endpoint. Other
        current backends store internal service names here and publish the
        runtime on localhost.
        """
        if cfg.wizard.run_mode != RunMode.SERVER:
            return

        runtime_container = container_set.runtime
        if runtime_container is None:
            raise ValueError(
                "Server mode requires `runtime` in wizard.run_sim_services"
            )

        runtime_addresses = runtime_container.get_all_addresses()
        if not runtime_addresses:
            raise ValueError("Runtime server mode requires a runtime address")

        runtime_address = runtime_addresses[0]
        client_host = (
            socket.gethostname() if runtime_address.host == "0.0.0.0" else "localhost"
        )
        endpoint = {
            "host": client_host,
            "port": runtime_address.port,
        }
        self._write_config("generated-runtime-server.yaml", endpoint)
        logger.debug("Generated runtime server endpoint")

    def _generate_trafficsim_config(self, cfg: Any) -> None:
        """Generate traffic simulation configuration."""
        if not hasattr(cfg, "trafficsim"):
            return

        trafficsim_config = OmegaConf.to_container(cfg.trafficsim, resolve=True)
        assert isinstance(trafficsim_config, dict)

        self._write_config("trafficsim-config.yaml", trafficsim_config)
        logger.debug("Generated trafficsim config")

    def _generate_eval_config(self, cfg: AlpasimConfig, scenes: list[Scene]) -> None:
        """Generate evaluation configuration."""
        if not hasattr(cfg, "eval"):
            return

        eval_config = OmegaConf.to_container(cfg.eval, resolve=True)
        assert isinstance(eval_config, dict)

        if cfg.wizard.scenario_rule_sources:
            rules = eval_config["scorers"].setdefault("scenario_rules", {})
            if rules.get("annotations_path") is not None:
                raise ValueError(
                    "Choose either a scenario_rules preset or an explicit annotations_path"
                )
            snapshot = _snapshot_scenario_rules(
                cfg.wizard.scenario_rule_sources, scenes, self.log_dir
            )
            rules["annotations_path"] = str(Path("/mnt/log_dir") / snapshot)
        self._write_config("eval-config.yaml", eval_config)
        logger.debug("Generated eval config")

    def _generate_driver_config(self, cfg: Any) -> None:
        """Generate driver configuration."""
        if not hasattr(cfg, "driver"):
            return

        driver_config = OmegaConf.to_container(cfg.driver, resolve=True)
        assert isinstance(driver_config, dict)

        self._write_config("driver-config.yaml", driver_config)
        logger.debug("Generated driver config")

    def _generate_controller_config(self, cfg: Any) -> None:
        """Generate controller configuration."""
        if not hasattr(cfg, "controller"):
            return

        controller_config = OmegaConf.to_container(cfg.controller, resolve=True)
        assert isinstance(controller_config, dict)

        self._write_config("controller-config.yaml", controller_config)
        logger.debug("Generated controller config")

    def _load_or_create_run_metadata(self, cfg: Any) -> dict[str, Any]:
        """Load existing run metadata, or create it for a new run.

        Makes sure e.g. run_uuid stays the same across restarts of the same run.
        """
        metadata_path = self.log_dir / "run_metadata.yaml"
        if metadata_path.exists():
            run_metadata = read_yaml(str(metadata_path))
            run_metadata.setdefault("run_uuid", str(uuid.uuid4()))
            return run_metadata

        run_uuid = (
            uuid.UUID(cfg.wizard.prometheus.run_uuid)
            if cfg.wizard.prometheus.run_uuid
            else uuid.uuid4()
        )
        run_name = (
            cfg.wizard.run_name
            or os.environ.get("SLURM_JOB_NAME", None)
            or f"LR-{run_uuid}"
        )

        suite_configs = list(cfg.scenes.suite_configs or [])

        run_metadata = {
            "run_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_name": run_name,
            "run_uuid": str(run_uuid),
            "slurm_job_id": cfg.wizard.slurm_job_id,
            "run_user": str(os.environ.get("USER", "unknownUser")),
            "run_dir": str(os.environ.get("PWD", "unknownDir")),
            "run_args": str(os.environ.get("SLURM_JOB_ARGS", "unknownArgs")),
            "submitter": (
                cfg.wizard.submitter if hasattr(cfg.wizard, "submitter") else None
            ),
            "description": (
                cfg.wizard.description if hasattr(cfg.wizard, "description") else None
            ),
            "scene_suite_ids": [
                scene_suite_id_from_csv_path(suite.csv_path) for suite in suite_configs
            ],
        }
        return run_metadata

    def _save_wizard_config(self, cfg: Any) -> None:
        """Save the complete wizard configuration."""
        # Save resolved config
        wizard_config_path = self.log_dir / "wizard-config.yaml"
        with open(wizard_config_path, "w") as cfg_file:
            OmegaConf.save(cfg, f=cfg_file, resolve=True)

        # Save loadable config
        wizard_config_path_loadable = self.log_dir / "wizard-config-loadable.yaml"
        save_loadable_wizard_config(cfg, str(wizard_config_path_loadable))

        logger.debug("Saved wizard configurations")

    def _write_scene_manifest(self, context: WizardContext) -> None:
        """Record selected suite inputs and the resolved scenes."""
        suites = []
        for config in context.cfg.scenes.suite_configs or []:
            path = Path(config.csv_path)
            normalized = normalize_scene_suite_catalog(
                pl.read_csv(path, infer_schema_length=0),
                source=str(path),
            )
            canonical_csv = normalized.select(SCENE_SUITE_COLUMNS).write_csv().encode()
            suite = {
                "scene_suite_id": scene_suite_id_from_csv_path(path),
                "csv_path": str(path.resolve()),
                "source_sha256": hashlib.sha256(canonical_csv).hexdigest(),
                "t0_offset_us": config.t0_offset_us,
            }
            suites.append(suite)

        manifest = {
            "scene_suites": suites,
            "scenes": [
                {
                    "source": self._serialize_data_source(scene.source),
                    "policy_start_us": scene.policy_start_us,
                }
                for scene in context.scene_list
            ],
        }
        materialization = context.scene_materialization
        if materialization is not None:
            manifest["scene_materialization"] = {
                "simulation_timing": {
                    "force_gt_duration_us": materialization.force_gt_duration_us,
                    "n_sim_steps": materialization.n_sim_steps,
                    "control_timestep_us": materialization.control_timestep_us,
                },
                "requested_count": materialization.requested_count,
                "accepted_count": materialization.accepted_count,
                "rejected_count": materialization.rejected_count,
                "invalid_percent": round(materialization.invalid_percent, 6),
                "rejection_counts": materialization.rejection_counts,
                "accepted_sha256": materialization.accepted_sha256,
                "rejections": [
                    {
                        "source": self._serialize_data_source(rejection.scene.source),
                        "policy_start_us": rejection.scene.policy_start_us,
                        "reason": rejection.reason.value,
                        **(
                            {"clip_duration_us": rejection.clip_duration_us}
                            if rejection.clip_duration_us is not None
                            else {}
                        ),
                        **(
                            {"requested_end_us": rejection.requested_end_us}
                            if rejection.requested_end_us is not None
                            else {}
                        ),
                    }
                    for rejection in materialization.rejections
                ],
            }
        # Model startup may consume this inventory before services are ready.
        manifest_path = self._write_config("scene-manifest.yaml", manifest, atomic=True)
        if materialization is not None:
            logger.info(
                "Recorded accepted scene population in %s (sha256=%s)",
                manifest_path,
                materialization.accepted_sha256,
            )

    def _write_config(self, filename: str, data: Dict, *, atomic: bool = False) -> Path:
        """Write configuration to file."""
        filepath = self.log_dir / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        write_path = filepath.with_name(f".{filepath.name}.tmp") if atomic else filepath
        write_yaml(data, str(write_path))
        if atomic:
            write_path.replace(filepath)
        return filepath

    def cleanup_central_file_sd(self) -> None:
        """Remove this run's central file-SD publication after deployment exits."""
        if self._central_file_sd_path is None:
            return
        try:
            self._central_file_sd_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning(
                "Failed to remove Prometheus file-SD %s: %s",
                self._central_file_sd_path,
                exc,
            )

    def _remove_none_values(self, d: Any) -> Any:
        """Recursively remove all keys with None values from the dictionary."""
        if not isinstance(d, dict):
            return d
        return {k: self._remove_none_values(v) for k, v in d.items() if v is not None}

    def get_runtime_config_name(self) -> str:
        """Get the runtime configuration filename."""
        task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        return f"generated-user-config-{task_id}.yaml"
