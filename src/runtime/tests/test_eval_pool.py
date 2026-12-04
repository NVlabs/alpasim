# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Regression coverage for the evaluation pool in eval_pool.

Locks in the failure seen on AlpaGym jobs 6657760 and 6664486: the eval pool's
named semaphores were deleted from the node-shared ``/dev/shm`` during the long
gap between pool creation and the first evaluation, so the worker that started
then died in ``SemLock._rebuild`` and every evaluation failed with
``BrokenProcessPool``. Starting every worker at creation must make the pool
immune to that — every worker, because one late starter breaks the whole pool.

The shared-pool tests check that calls from several workers run in one pool and
that each result or error comes back to the worker that sent the call.
"""

from __future__ import annotations

import glob
import multiprocessing as mp
import os
import pickle
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import alpasim_runtime.worker.eval_pool as eval_pool_module
import pytest
from alpasim_runtime.worker.eval_pool import (
    EvalPoolChannel,
    SharedEvalClient,
    SharedEvalPool,
    create_eval_executor,
)

# The hard-coded shared-memory path is the point: these tests reproduce a
# failure that only happens because the pool's semaphores live in a node-shared
# namespace. Hence the S108 suppression rather than a temp directory.
SEM_GLOB = "/dev/shm/sem.mp-*"  # noqa: S108

# Deleting the names behind multiprocessing's back leaves its own finalizer
# unlinking something that is already gone. That noise is what these tests
# simulate, so it is not a finding.
pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnraisableExceptionWarning"
)


def _unlink_new_semaphores(before: set[str]) -> None:
    """Delete the semaphore names that appeared since *before* was sampled.

    Stands in for the node-side cleanup that removed them in production. Only
    names this test's pool created are touched, and a name that the real
    cleaner got to first is not an error.
    """
    for path in set(glob.glob(SEM_GLOB)) - before:
        Path(path).unlink(missing_ok=True)


def _pid_after_pause() -> int:
    """Hold a worker slot long enough that one worker cannot serve the batch."""
    time.sleep(0.5)
    return os.getpid()


def test_eval_pool_survives_semaphore_unlink() -> None:
    """The pool keeps working after its /dev/shm semaphore names vanish."""
    before = set(glob.glob(SEM_GLOB))
    executor = create_eval_executor(max_workers=2)
    try:
        _unlink_new_semaphores(before)

        # Without the eager start this raises BrokenProcessPool: the first
        # worker starts here and dies in SemLock._rebuild (FileNotFoundError).
        assert executor.submit(int, 7).result(timeout=60) == 7
    finally:
        executor.shutdown(wait=True)


def test_every_slot_gets_a_worker_when_warmup_stalls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A descheduled warmup still leaves one live worker per slot.

    The executor skips starting a worker whenever another is already idle, so
    spreading the warmup submissions out can leave most slots empty. Those
    slots then start their worker later, after the semaphores are gone — the
    original failure, reached by a slower road.
    """
    unpatched_submit = ProcessPoolExecutor.submit

    def stalling_submit(self, fn, /, *args, **kwargs):  # type: ignore[no-untyped-def]
        """Submit, then stall the caller long enough for a worker to go idle."""
        future = unpatched_submit(self, fn, *args, **kwargs)
        time.sleep(0.2)
        return future

    monkeypatch.setattr(ProcessPoolExecutor, "submit", stalling_submit)
    before = set(glob.glob(SEM_GLOB))
    executor = create_eval_executor(max_workers=3)
    try:
        _unlink_new_semaphores(before)

        # Three concurrent slow tasks need three workers. Any slot whose worker
        # had not started yet has to start one now, and would die doing so.
        futures = [executor.submit(_pid_after_pause) for _ in range(3)]
        assert len({future.result(timeout=60) for future in futures}) == 3
    finally:
        executor.shutdown(wait=True)


@pytest.fixture
def shared_pool() -> Iterator[SharedEvalPool]:
    """One evaluation process shared by two workers."""
    pool = SharedEvalPool(max_workers=1, num_workers=2, context=mp.get_context("spawn"))
    try:
        yield pool
    finally:
        pool.shutdown()


def test_shared_pool_returns_each_result_to_its_worker(
    shared_pool: SharedEvalPool,
) -> None:
    """Both workers' calls run in the one pool process and come back to the caller."""
    clients = [
        SharedEvalClient(shared_pool.channel(i), parent_pid=None) for i in range(2)
    ]
    try:
        powers = [client.submit(pow, 2, 10 + i) for i, client in enumerate(clients)]
        pids = [client.submit(os.getpid) for client in clients]

        assert [f.result(timeout=60) for f in powers] == [1024, 2048]
        assert len({f.result(timeout=60) for f in pids} | {os.getpid()}) == 2
    finally:
        for client in clients:
            client.shutdown()


def test_shared_pool_raises_evaluation_errors_at_the_caller(
    shared_pool: SharedEvalPool,
) -> None:
    client = SharedEvalClient(shared_pool.channel(0), parent_pid=None)
    try:
        with pytest.raises(ValueError, match="invalid literal"):
            client.submit(int, "not a number").result(timeout=60)
        with pytest.raises((pickle.PicklingError, AttributeError)):
            client.submit(lambda: 1)
    finally:
        client.shutdown()


def test_shared_pool_shutdown_returns_when_a_worker_holds_the_request_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker killed mid-write keeps the queue's write lock; shutdown must not hang."""
    monkeypatch.setattr(eval_pool_module, "_DISPATCHER_JOIN_TIMEOUT_S", 0.5)
    pool = SharedEvalPool(max_workers=1, num_workers=1, context=mp.get_context("spawn"))
    write_lock = pool._request_queue._wlock
    write_lock.acquire()
    try:
        stopper = threading.Thread(target=pool.shutdown)
        stopper.start()
        stopper.join(timeout=30)
        assert not stopper.is_alive()
    finally:
        # Lets the sentinel through, so the dispatcher thread exits.
        write_lock.release()


def test_client_fails_pending_calls_when_the_parent_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eval_pool_module, "_PARENT_POLL_TIMEOUT_S", 0.05)
    context = mp.get_context("spawn")
    channel = EvalPoolChannel(
        worker_id=0, request_queue=context.Queue(), result_queue=context.Queue()
    )
    client = SharedEvalClient(channel, parent_pid=os.getppid())
    try:
        # Nothing serves the request queue, so this call waits for a reply.
        pending = client.submit(pow, 2, 10)
        # As if the parent died and the worker was reparented.
        monkeypatch.setattr(os, "getppid", lambda: -1)

        with pytest.raises(RuntimeError, match="runtime parent exited"):
            pending.result(timeout=30)
        with pytest.raises(RuntimeError, match="runtime parent exited"):
            client.submit(pow, 2, 10)
    finally:
        client.shutdown()
