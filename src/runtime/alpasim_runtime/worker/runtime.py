# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import os
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Queue
from multiprocessing.process import BaseProcess
from operator import methodcaller
from queue import Empty as QueueEmpty
from typing import Any

from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_runtime.config import SimulatorConfig
from alpasim_runtime.ego_masks import EgoMaskOverride
from alpasim_runtime.nav_route import NavRouteLibrary
from alpasim_runtime.worker.eval_pool import SharedEvalPool
from alpasim_runtime.worker.ipc import (
    SHUTDOWN_SENTINEL,
    AssignedRolloutJob,
    JobResult,
    WorkerArgs,
)
from alpasim_runtime.worker.main import worker_async_main, worker_main

from eval.schema import EvalConfig

logger = logging.getLogger(__name__)

_RESULT_POLL_TIMEOUT_S = 30.0
_SPAWN_CONTEXT = mp.get_context("spawn")
# Worker processes started at the same time. Each start blocks until its child
# has imported the runtime and read its arguments, ~2.8 s per worker on IAD, so
# 256 serial starts took 12 min. 32 at a time bounds the import burst on the
# shared file systems.
_CONCURRENT_STARTS = 32


def _start_concurrently(processes: list[BaseProcess]) -> None:
    """Start *processes*, up to ``_CONCURRENT_STARTS`` at a time."""
    if not processes:
        return
    with ThreadPoolExecutor(
        max_workers=min(_CONCURRENT_STARTS, len(processes)),
        thread_name_prefix="worker-start",
    ) as pool:
        # list() re-raises the first failed start.
        list(pool.map(methodcaller("start"), processes))


class WorkerRuntime:
    """Manages worker lifecycle for both inline (W=1) and subprocess (W>1) modes."""

    def __init__(
        self,
        *,
        job_queue: Queue,
        result_queue: Queue,
        worker_args: list[WorkerArgs],
        inline_main: Callable[[], Coroutine[Any, Any, None]] | None = None,
        eval_pool: SharedEvalPool | None = None,
    ) -> None:
        self._job_queue = job_queue
        self._result_queue = result_queue
        self._inline_main = inline_main
        self._eval_pool = eval_pool
        self._ready_events = [
            args.ready_event for args in worker_args if args.ready_event is not None
        ]
        self._workers: list[BaseProcess] = []
        self._inline_task: asyncio.Task[None] | None = None

        if inline_main is not None:
            self._inline_task = asyncio.create_task(inline_main())
        else:
            self._workers = [
                _SPAWN_CONTEXT.Process(target=worker_main, args=(args,))
                for args in worker_args
            ]
            _start_concurrently(self._workers)

    async def wait_until_ready(self, timeout: float) -> None:
        """Wait until every worker has finished initialization."""
        deadline = asyncio.timeout(timeout)
        try:
            async with deadline:
                while not self._startup_workers_ready():
                    await asyncio.sleep(0.05)
        except TimeoutError:
            # At expiry, a set readiness flag wins over the timer, but a crash wins over both.
            if not deadline.expired() or not self._startup_workers_ready():
                raise

    def _startup_workers_ready(self) -> bool:
        try:
            self.check_for_crashes()
        except RuntimeError:
            if self._inline_task is not None and self._inline_task.done():
                self._inline_task = None
            raise
        return all(event.is_set() for event in self._ready_events)

    def submit_assigned_job(self, job: AssignedRolloutJob) -> None:
        self._job_queue.put(job)

    def _poll_result_sync(self) -> JobResult | None:
        try:
            return self._result_queue.get(timeout=_RESULT_POLL_TIMEOUT_S)
        except QueueEmpty:
            return None

    async def poll_result(self) -> JobResult | None:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._poll_result_sync)

    async def stop(self) -> None:
        """Stop all workers, using sentinels when the workers have started."""
        graceful = all(event.is_set() for event in self._ready_events)
        try:
            if self._inline_main is not None:
                await self._stop_inline(graceful)
            else:
                await self._stop_subprocess(graceful)
        finally:
            if self._eval_pool is not None:
                self._eval_pool.shutdown()
                self._eval_pool = None

    async def _stop_inline(self, graceful: bool) -> None:
        if self._inline_task is None:
            return
        if graceful:
            self._job_queue.put(SHUTDOWN_SENTINEL)
            await self._inline_task
        else:
            self._inline_task.cancel()
            await asyncio.gather(self._inline_task, return_exceptions=True)
        self._inline_task = None

    async def _stop_subprocess(self, graceful: bool) -> None:
        if not self._workers:
            return

        if graceful:
            for _ in self._workers:
                self._job_queue.put(SHUTDOWN_SENTINEL)
        else:
            for proc in self._workers:
                proc.terminate()

        for worker_idx, proc in enumerate(self._workers):
            proc.join(timeout=30)
            if proc.is_alive():
                logger.warning(
                    "Worker %d did not exit gracefully, terminating", worker_idx
                )
                proc.terminate()
                proc.join(timeout=5)
            elif proc.exitcode != 0:
                logger.error("Worker %d exited with code %s", worker_idx, proc.exitcode)
        self._workers.clear()

    def check_for_crashes(self) -> None:
        """Raise RuntimeError if a worker has died unexpectedly.

        Checks both subprocess workers (W>1) and the inline async task (W=1).
        """
        if self._inline_task is not None and self._inline_task.done():
            if self._inline_task.cancelled():
                raise RuntimeError("Inline worker task was cancelled unexpectedly.")
            exc = self._inline_task.exception()
            if exc is not None:
                raise RuntimeError("Inline worker crashed.") from exc

        dead_workers = [
            (idx, proc)
            for idx, proc in enumerate(self._workers)
            if not proc.is_alive() and proc.exitcode != 0
        ]
        if not dead_workers:
            return

        for worker_idx, proc in dead_workers:
            logger.error("Worker %d died with exit code %s", worker_idx, proc.exitcode)
        raise RuntimeError(f"{len(dead_workers)} worker(s) crashed.")


def start_worker_runtime(
    config: SimulatorConfig,
    *,
    user_config_path: str,
    num_consumers: int,
    log_dir: str,
    eval_config: EvalConfig,
    version_ids: RolloutMetadata.VersionIds,
    nav_routes: NavRouteLibrary | None = None,
    ego_mask_overrides: dict[str, EgoMaskOverride] | None = None,
    artifact_paths: dict[str, str] | None = None,
) -> WorkerRuntime:
    """Create and start a WorkerRuntime for the given configuration.

    For ``nr_workers=1``, runs inline in the current process as an async task.
    For ``nr_workers>1``, spawns subprocess workers.
    """
    nr_workers = config.user.nr_workers
    prometheus = config.user.prometheus
    worker_ports = list(prometheus.worker_ports)
    job_queue: Queue = _SPAWN_CONTEXT.Queue()
    result_queue: Queue = _SPAWN_CONTEXT.Queue()
    # Without eval_processes, one process per consumer of every worker, so no
    # rollout waits for one.
    eval_pool = SharedEvalPool(
        max_workers=config.user.eval_processes or nr_workers * num_consumers,
        num_workers=nr_workers,
        context=_SPAWN_CONTEXT,
    )

    try:
        if nr_workers == 1:
            args = WorkerArgs(
                worker_id=0,
                num_workers=1,
                job_queue=job_queue,
                result_queue=result_queue,
                num_consumers=num_consumers,
                user_config_path=user_config_path,
                log_dir=log_dir,
                eval_config=eval_config,
                version_ids=version_ids,
                parent_pid=None,
                telemetry_port=worker_ports[0],
                eval_channel=eval_pool.channel(0),
                ego_mask_overrides=ego_mask_overrides,
                log_level=logger.getEffectiveLevel(),
                nav_routes=nav_routes,
                ready_event=_SPAWN_CONTEXT.Event(),
                artifact_paths=artifact_paths,
            )
            runtime = WorkerRuntime(
                job_queue=job_queue,
                result_queue=result_queue,
                worker_args=[args],
                inline_main=lambda: worker_async_main(args),
                eval_pool=eval_pool,
            )
        else:
            parent_pid = os.getpid()
            all_args = [
                WorkerArgs(
                    worker_id=worker_id,
                    num_workers=nr_workers,
                    job_queue=job_queue,
                    result_queue=result_queue,
                    num_consumers=num_consumers,
                    user_config_path=user_config_path,
                    log_dir=log_dir,
                    eval_config=eval_config,
                    version_ids=version_ids,
                    parent_pid=parent_pid,
                    telemetry_port=worker_ports[worker_id],
                    eval_channel=eval_pool.channel(worker_id),
                    ego_mask_overrides=ego_mask_overrides,
                    log_level=logger.getEffectiveLevel(),
                    nav_routes=nav_routes,
                    ready_event=_SPAWN_CONTEXT.Event(),
                    artifact_paths=artifact_paths,
                )
                for worker_id in range(nr_workers)
            ]
            runtime = WorkerRuntime(
                job_queue=job_queue,
                result_queue=result_queue,
                worker_args=all_args,
                eval_pool=eval_pool,
            )
    except BaseException:
        # No WorkerRuntime exists yet to stop the pool.
        eval_pool.shutdown()
        raise

    return runtime
