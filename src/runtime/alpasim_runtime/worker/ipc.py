# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
Inter Process Communication (IPC) message types and helpers for worker pool communication.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from multiprocessing import Queue
from multiprocessing.synchronize import Event
from time import monotonic
from typing import Literal

from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_runtime.address_pool import ServiceAddress
from alpasim_runtime.ego_masks import EgoMaskOverride
from alpasim_runtime.nav_route import NavRouteLibrary
from alpasim_runtime.worker.eval_pool import EvalPoolChannel
from alpasim_utils.types import Scene

from eval.scenario_evaluator import ScenarioEvalResult
from eval.schema import EvalConfig

logger = logging.getLogger(__name__)

DispatchKind = Literal[
    "fifo",
    "cached_affine",
    "cold_initial",
    "cold_replica",
]


@dataclass
class ServiceEndpoints:
    """Concrete service addresses assigned to a single job."""

    driver: ServiceAddress
    renderer: ServiceAddress
    physics: ServiceAddress
    trafficsim: ServiceAddress
    controller: ServiceAddress
    frame_quality: ServiceAddress = field(
        default_factory=lambda: ServiceAddress("skip", skip=True)
    )


@dataclass
class PendingRolloutJob:
    """Job created by parent before service assignment.

    Parent-side only; never crosses the worker queue (see AssignedRolloutJob).
    """

    # Request identifier for daemon-mode routing and batch compatibility.
    request_id: str
    # Unique identifier for tracking this job in results and logs
    job_id: str
    # Complete scene selected by the runtime registry.
    scene: Scene
    # Index of rollout spec in SimulationRequest.rollout_specs
    rollout_spec_index: int
    # Optional; empty ⇒ runtime generates the UUID. See RolloutSpec in runtime.proto.
    session_uuid: str = ""
    # Session seed for this rollout; 0 ⇒ services pick a random one. See RolloutSpec.
    session_seed: int = 0
    # Serialized parent ego history, or None for an ordinary rollout.
    ego_history_bytes: bytes | None = None
    # Number of failed attempts before this pending attempt.
    retry_attempt: int = 0
    # Creation time (monotonic clock); basis for scheduler-wait telemetry.
    enqueued_at: float = field(default_factory=monotonic)
    image_transport_profile: str = ""
    raw_renderer_by_driver: dict[str, str] = field(default_factory=dict)


@dataclass
class AssignedRolloutJob:
    """Job sent from parent to worker via job_queue."""

    # Request identifier for daemon-mode routing and batch compatibility.
    request_id: str
    # Unique identifier for tracking this job in results and logs
    job_id: str
    # Complete scene selected by the runtime registry.
    scene: Scene
    # Index of rollout spec in SimulationRequest.rollout_specs
    rollout_spec_index: int
    # Concrete service addresses assigned by the parent dispatch loop.
    endpoints: ServiceEndpoints
    # Bounded scheduler decision metadata for worker-side telemetry.
    dispatch_kind: DispatchKind
    scheduler_wait_seconds: float
    # Optional; empty ⇒ runtime generates the UUID. See RolloutSpec in runtime.proto.
    session_uuid: str = ""
    # Session seed for this rollout; 0 ⇒ services pick a random one. See RolloutSpec.
    session_seed: int = 0
    # Serialized parent ego history, or None for an ordinary rollout.
    ego_history_bytes: bytes | None = None
    # Internal storage contract bound by the original request admission.
    image_transport_profile: str = ""


@dataclass
class JobResult:
    """Result sent from worker to parent via result_queue."""

    # Request identifier used to route results to waiting callers.
    request_id: str
    job_id: str
    # Index of rollout spec in SimulationRequest.rollout_specs
    rollout_spec_index: int
    success: bool
    error: str | None
    error_traceback: str | None  # Full traceback for debugging
    rollout_uuid: str | None
    error_code: int = 0
    # Evaluation metrics from in-runtime evaluation (if enabled).
    # Contains timestep_metrics, aggregated_metrics, and metrics_df.
    # None if evaluation is disabled or failed.
    eval_result: ScenarioEvalResult | None = None


class _ShutdownSentinel:
    """Unique sentinel class for shutdown signal. Distinct from None (timeout returns None)."""

    pass


SHUTDOWN_SENTINEL = _ShutdownSentinel()


@dataclass
class WorkerArgs:
    """Arguments passed to a subprocess worker."""

    worker_id: int
    num_workers: int
    job_queue: Queue  # Queue[AssignedRolloutJob | _ShutdownSentinel]
    result_queue: Queue  # Queue[JobResult]
    num_consumers: int  # Number of concurrent consumer tasks for this worker
    user_config_path: (
        str  # Needed for user config (simulation_config, scenes, endpoints, etc.)
    )
    log_dir: str  # Root directory for outputs (asl/, metrics/, txt-logs/)
    eval_config: EvalConfig
    telemetry_port: int  # Port for this worker's Prometheus metrics endpoint
    log_level: int
    eval_channel: EvalPoolChannel  # Queues to the runtime's shared evaluation pool
    # Canonical version IDs computed once by the parent process.
    version_ids: RolloutMetadata.VersionIds | None = None
    # For orphan detection in subprocess mode. None disables detection (inline mode).
    parent_pid: int | None = None
    # Route indices for navigation instructions, resolved once by the parent.
    nav_routes: NavRouteLibrary | None = None
    # Clip ID to USDZ path index, built once by the parent.
    artifact_paths: dict[str, str] | None = None
    ego_mask_overrides: dict[str, EgoMaskOverride] | None = None
    ready_event: Event | None = None
