# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""TrafficService request routing and the per-session registry shared by every traffic model."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from alpasim_grpc.v0 import common_pb2, traffic_pb2, traffic_pb2_grpc
from alpasim_trafficsim.grpc import API_VERSION_MESSAGE, VersionId

import grpc

SessionT = TypeVar("SessionT")


class TrafficServiceServicer(
    traffic_pb2_grpc.TrafficServiceServicer, ABC, Generic[SessionT]
):
    """Validates requests and keeps one locked session per ``session_uuid``.

    A traffic model subclasses this with its own session type: it builds the
    session from a validated ``start_session`` request, answers ``simulate``
    for it and reports the scenes it can serve.
    """

    def __init__(self, server: grpc.Server | None, *, service_version: str) -> None:
        self._server = server
        self._registry_lock = threading.Lock()
        self._sessions: dict[str, SessionT] = {}
        self._session_locks: dict[str, threading.Lock] = {}
        self._service_version = service_version

    @abstractmethod
    def _build_session(
        self,
        request: traffic_pb2.TrafficSessionRequest,
        context: grpc.ServicerContext,
    ) -> SessionT | None:
        """Build the session of a validated request, or set the error status on ``context`` and return None."""

    @abstractmethod
    def _log_session_started(
        self,
        request: traffic_pb2.TrafficSessionRequest,
        session_state: SessionT,
    ) -> None:
        """Log the registered session."""

    @abstractmethod
    def _simulate_session(
        self,
        request: traffic_pb2.TrafficRequest,
        context: grpc.ServicerContext,
        session_state: SessionT,
    ) -> traffic_pb2.TrafficReturn:
        """Answer ``simulate`` for a session while its lock is held."""

    @abstractmethod
    def _log_session_closed(self, session_uuid: str, session_state: SessionT) -> None:
        """Log the removed session."""

    @property
    @abstractmethod
    def _minimum_history_length_us(self) -> int:
        """Log history the model needs before it takes an object over, reported by ``get_metadata``."""

    def start_session(
        self,
        request: traffic_pb2.TrafficSessionRequest,
        context: grpc.ServicerContext,
    ) -> common_pb2.SessionRequestStatus:
        if not request.session_uuid:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("session_uuid is required")
            return common_pb2.SessionRequestStatus()
        if not request.scene_id:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("scene_id is required")
            return common_pb2.SessionRequestStatus()
        if not request.logged_object_trajectories:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("at least one logged_object_trajectory is required")
            return common_pb2.SessionRequestStatus()

        session_state = self._build_session(request, context)
        if session_state is None:
            return common_pb2.SessionRequestStatus()

        with self._registry_lock:
            if request.session_uuid in self._sessions:
                context.set_code(grpc.StatusCode.ALREADY_EXISTS)
                context.set_details(
                    f"Session already exists for session_uuid: {request.session_uuid}"
                )
                return common_pb2.SessionRequestStatus()
            self._sessions[request.session_uuid] = session_state
            self._session_locks[request.session_uuid] = threading.Lock()

        self._log_session_started(request, session_state)
        return common_pb2.SessionRequestStatus()

    def close_session(
        self,
        request: traffic_pb2.TrafficSessionCloseRequest,
        context: grpc.ServicerContext,
    ) -> common_pb2.Empty:
        with self._registry_lock:
            removed = self._sessions.pop(request.session_uuid, None)
            self._session_locks.pop(request.session_uuid, None)

            if removed is None:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details(f"Unknown session_uuid: {request.session_uuid}")
                return common_pb2.Empty()

        self._log_session_closed(request.session_uuid, removed)
        return common_pb2.Empty()

    def simulate(
        self,
        request: traffic_pb2.TrafficRequest,
        context: grpc.ServicerContext,
    ) -> traffic_pb2.TrafficReturn:
        with self._registry_lock:
            session_state = self._sessions.get(request.session_uuid)
            session_lock = self._session_locks.get(request.session_uuid)
        if session_state is None or session_lock is None:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(f"Unknown session_uuid: {request.session_uuid}")
            return traffic_pb2.TrafficReturn()

        with session_lock:
            # close_session removes the entry before waiting for an in-flight
            # request. Revalidate after acquiring the lock so a request that was
            # queued behind close cannot mutate detached session state.
            with self._registry_lock:
                session_is_current = (
                    self._sessions.get(request.session_uuid) is session_state
                    and self._session_locks.get(request.session_uuid) is session_lock
                )
            if not session_is_current:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details(f"Unknown session_uuid: {request.session_uuid}")
                return traffic_pb2.TrafficReturn()
            return self._simulate_session(request, context, session_state)

    def get_metadata(
        self,
        request: common_pb2.Empty,
        context: grpc.ServicerContext,
    ) -> traffic_pb2.TrafficModuleMetadata:
        del request, context
        return traffic_pb2.TrafficModuleMetadata(
            version_id=VersionId(
                version_id=self._service_version,
                git_hash="",
                grpc_api_version=API_VERSION_MESSAGE,
            ),
            minimum_history_length_us=self._minimum_history_length_us,
        )

    def shut_down(self, request, context):
        context.add_callback(self._shut_down)
        return common_pb2.Empty()

    def _shut_down(self):
        self._server.stop(0)
