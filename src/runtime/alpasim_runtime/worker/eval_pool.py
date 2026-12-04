# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The evaluation process pool, shared by every worker of one runtime.

Each evaluation process imports the scoring stack (torch, trajdata, polars, ...)
and keeps its shared libraries mapped. Inside a container whose image is served
by fuse-overlayfs, every mapped file of every process holds one descriptor of
the overlay daemon, whose limit (131072 on IAD, not raisable by users) covers
the whole container. A pool per worker made the process count, and with it the
descriptors, grow with the worker count: 160 workers with one evaluation process
each held ~71k. One pool in the parent, sized to the evaluation load, removes
that coupling. Workers reach it through ``SharedEvalClient``, an ``Executor``
that ships each call to the parent as pickled bytes.

The pool's internal queue locks are named POSIX semaphores in ``/dev/shm``, and
container runtimes commonly bind-mount the host's ``/dev/shm``, so the names
live in a node-shared namespace. ``ProcessPoolExecutor`` starts its workers on
demand, at submission time — which can be an hour after pool creation when
workspace setup is slow. Anything that removes the semaphore files in that
window (host-level cleanup has been observed doing so on shared clusters) makes
the next worker die in ``SemLock._rebuild`` with ``FileNotFoundError``, breaking
the pool and with it every evaluation of the runtime.

Starting the workers at creation closes the window: a process that has opened a
semaphore keeps it alive through its file descriptor, so unlinking the name
afterwards is harmless. Every worker has to start, not most of them — one late
worker breaks the whole pool — and the executor skips a start whenever some
worker is already idle. So the warmup tasks are held in their initializer until
the last worker is up, and only then released.
"""

from __future__ import annotations

import functools
import itertools
import logging
import multiprocessing as mp
import os
import pickle
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing import Queue
from multiprocessing.context import SpawnContext
from typing import Any

logger = logging.getLogger(__name__)

# Backstop for workers left waiting if the parent dies mid-warmup. Only an
# upper bound on worker startup; the gate normally opens in milliseconds.
_GATE_TIMEOUT_S = 300.0
_DISPATCHER_JOIN_TIMEOUT_S = 10.0
# How often a worker waiting for evaluation results checks that its parent lives.
_PARENT_POLL_TIMEOUT_S = 10.0


def _warmup() -> None:
    """No-op task whose only purpose is to make the executor start a worker."""


def create_eval_executor(max_workers: int) -> ProcessPoolExecutor:
    """Create the eval pool with every worker started before returning.

    spawn (not fork) so we don't fork with live gRPC client threads. One warmup
    task per slot is submitted because the executor starts workers on demand,
    and each worker blocks on *gate* in its initializer so that none can report
    itself idle — and cost a later slot its worker — before the last one starts.
    """
    ctx = mp.get_context("spawn")
    gate = ctx.Event()
    executor = ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=ctx,
        initializer=gate.wait,
        initargs=(_GATE_TIMEOUT_S,),
    )
    try:
        futures = [executor.submit(_warmup) for _ in range(max_workers)]
        gate.set()
        for future in futures:
            future.result()
    except BaseException:
        # Open the gate first: a worker still blocked in its initializer would
        # hold shutdown(wait=True) until the backstop timeout expires.
        gate.set()
        executor.shutdown(wait=True)
        raise
    return executor


def _run_pickled(payload: bytes) -> bytes:
    """Run a pickled call in an evaluation process and return its pickled result.

    The parent forwards both as opaque bytes, so it never imports the result's
    types nor copies them through its own interpreter.
    """
    return pickle.dumps(pickle.loads(payload)())


def _pickled_exception(exc: BaseException) -> bytes:
    """Pickle *exc*, or a ``RuntimeError`` naming it when it does not pickle."""
    try:
        return pickle.dumps(exc)
    except Exception:  # noqa: BLE001 - any pickling failure gets the fallback
        return pickle.dumps(RuntimeError(f"{type(exc).__name__}: {exc}"))


@dataclass(frozen=True)
class EvalPoolChannel:
    """The queues one worker uses to reach the shared evaluation pool."""

    worker_id: int
    # (worker_id, request_id, pickled call), shared by all workers.
    request_queue: Queue
    # (request_id, succeeded, pickled result or exception), this worker's only.
    result_queue: Queue


class SharedEvalPool:
    """Evaluation processes in the runtime parent, serving all of its workers.

    A dispatcher thread moves requests from the shared queue into the process
    pool and each finished call back to the queue of the worker that sent it.
    When an evaluation process dies, the process pool breaks: the calls running
    in it fail, and the next request replaces it with a new pool.
    """

    def __init__(self, max_workers: int, num_workers: int, context: SpawnContext):
        self._max_workers = max_workers
        self._request_queue: Queue = context.Queue()
        self._result_queues: list[Queue] = [context.Queue() for _ in range(num_workers)]
        self._executor = create_eval_executor(max_workers=max_workers)
        self._dispatcher = threading.Thread(
            target=self._dispatch, name="eval-pool-dispatch", daemon=True
        )
        self._dispatcher.start()
        logger.info(
            "Shared evaluation pool: %d processes for %d workers",
            max_workers,
            num_workers,
        )

    def channel(self, worker_id: int) -> EvalPoolChannel:
        """Return the queues for *worker_id*."""
        return EvalPoolChannel(
            worker_id=worker_id,
            request_queue=self._request_queue,
            result_queue=self._result_queues[worker_id],
        )

    def _dispatch(self) -> None:
        while (request := self._request_queue.get()) is not None:
            worker_id, request_id, payload = request
            reply = functools.partial(self._reply, worker_id, request_id)
            try:
                self._submit(payload).add_done_callback(reply)
            except Exception as exc:  # noqa: BLE001 - e.g. a failed pool restart
                failed: Future[bytes] = Future()
                failed.set_exception(exc)
                reply(failed)

    def _submit(self, payload: bytes) -> Future[bytes]:
        try:
            return self._executor.submit(_run_pickled, payload)
        except BrokenProcessPool:
            logger.exception("Evaluation process pool broke; starting a new one")
            self._executor.shutdown(wait=False)
            self._executor = create_eval_executor(max_workers=self._max_workers)
            return self._executor.submit(_run_pickled, payload)

    def _reply(self, worker_id: int, request_id: int, future: Future[bytes]) -> None:
        exc = future.exception()
        if exc is None:
            message = (request_id, True, future.result())
        else:
            message = (request_id, False, _pickled_exception(exc))
        self._result_queues[worker_id].put(message)

    def shutdown(self) -> None:
        """Stop dispatching and the processes. Call after every worker exited.

        A worker killed while writing a request keeps the request queue's write
        lock, so the sentinel may never reach the dispatcher. Hence the bounded
        join, and ``cancel_join_thread`` so that the queue's feeder thread,
        blocked on that lock, does not hold up interpreter exit.
        """
        self._request_queue.cancel_join_thread()
        self._request_queue.put(None)
        self._dispatcher.join(timeout=_DISPATCHER_JOIN_TIMEOUT_S)
        if self._dispatcher.is_alive():
            logger.warning(
                "Evaluation pool dispatcher did not stop within %.0f s",
                _DISPATCHER_JOIN_TIMEOUT_S,
            )
        self._executor.shutdown(wait=True)
        for result_queue in self._result_queues:
            # Replies for workers that already exited have no reader left.
            result_queue.cancel_join_thread()


class SharedEvalClient(Executor):
    """Worker-side ``Executor`` that runs calls in the shared evaluation pool."""

    def __init__(self, channel: EvalPoolChannel, parent_pid: int | None):
        """*parent_pid* is the runtime parent's pid, or None when running inline."""
        self._channel = channel
        self._parent_pid = parent_pid
        self._request_ids = itertools.count()
        self._pending: dict[int, Future[Any]] = {}
        # Why no more results will arrive, once the reader has stopped.
        self._closed_reason: str | None = None
        self._lock = threading.Lock()
        self._reader = threading.Thread(
            target=self._read, name="eval-pool-results", daemon=True
        )
        self._reader.start()

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Future[Any]:
        # Pickling here makes an unpicklable call fail at its caller instead of
        # in the queue's feeder thread, which would drop it silently.
        payload = pickle.dumps(functools.partial(fn, *args, **kwargs))
        future: Future[Any] = Future()
        with self._lock:
            if self._closed_reason is not None:
                raise RuntimeError(self._closed_reason)
            request_id = next(self._request_ids)
            self._pending[request_id] = future
        self._channel.request_queue.put((self._channel.worker_id, request_id, payload))
        return future

    def _read(self) -> None:
        while True:
            try:
                message = self._channel.result_queue.get(timeout=_PARENT_POLL_TIMEOUT_S)
            except queue.Empty:
                if self._parent_pid is not None and os.getppid() != self._parent_pid:
                    # The pool lived in the parent, so no reply will arrive.
                    self._close("runtime parent exited")
                    return
                continue
            if message is None:
                return
            request_id, succeeded, payload = message
            with self._lock:
                future = self._pending.pop(request_id)
            if not future.set_running_or_notify_cancel():
                continue  # The caller cancelled the call; drop its result.
            try:
                outcome = pickle.loads(payload)
            except Exception as exc:  # noqa: BLE001 - fail this call, not the reader
                future.set_exception(exc)
                continue
            if succeeded:
                future.set_result(outcome)
            else:
                future.set_exception(outcome)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Stop reading results and fail the calls still waiting for one.

        Always waits for the reader thread, which exits at the sentinel.
        """
        self._channel.result_queue.put(None)
        self._reader.join()
        self._close("Evaluation pool client shut down")

    def _close(self, reason: str) -> None:
        """Fail the calls waiting for a result, and every later submission."""
        with self._lock:
            if self._closed_reason is None:
                self._closed_reason = reason
            pending, self._pending = self._pending, {}
        for future in pending.values():
            if future.set_running_or_notify_cancel():
                future.set_exception(RuntimeError(reason))
