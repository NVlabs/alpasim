# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Traffic service backed by the track-based IDM model: CPU only, no scene data."""

from __future__ import annotations

from dataclasses import dataclass

from alpasim_grpc.v0 import traffic_pb2
from alpasim_trafficsim.grpc.servicer import TrafficServiceServicer
from alpasim_trafficsim.grpc.session.updates import merge_object_trajectory_updates
from alpasim_trafficsim.track_idm.config import TrackIdmConfig
from alpasim_trafficsim.track_idm.predictor import (
    AgentMode,
    TrackIdmPredictor,
    TrafficRequestError,
)
from alpasim_utils.geometry import Trajectory, trajectory_from_grpc, trajectory_to_grpc
from loguru import logger

import grpc


@dataclass
class TrackIdmSessionState:
    scene_id: str
    handover_time_us: int
    closed_loop_trajectories: dict[str, Trajectory]
    """Logged trajectories with the runtime's updates merged in; the predictor reads the EGO entry."""
    predictor: TrackIdmPredictor


class TrackIdmTrafficServicer(TrafficServiceServicer[TrackIdmSessionState]):
    """Replays the log up to handover, then advances every object with :class:`TrackIdmPredictor`."""

    def __init__(
        self,
        server: grpc.Server | None = None,
        *,
        config: TrackIdmConfig,
        service_version: str = "track-idm-traffic-service",
    ) -> None:
        super().__init__(server, service_version=service_version)
        self._config = config

    def _build_session(
        self,
        request: traffic_pb2.TrafficSessionRequest,
        context: grpc.ServicerContext,
    ) -> TrackIdmSessionState | None:
        handover_time_us = int(request.handover_time_us)
        if handover_time_us <= 0:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("handover_time_us must be positive")
            return None
        try:
            predictor = TrackIdmPredictor(
                self._config,
                logged_objects=request.logged_object_trajectories,
                handover_time_us=handover_time_us,
            )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(f"could not build session from request: {exc}")
            return None
        return TrackIdmSessionState(
            scene_id=request.scene_id,
            handover_time_us=handover_time_us,
            closed_loop_trajectories={
                logged_object.object_id: trajectory_from_grpc(logged_object.trajectory)
                for logged_object in request.logged_object_trajectories
            },
            predictor=predictor,
        )

    def _log_session_started(
        self,
        request: traffic_pb2.TrafficSessionRequest,
        session_state: TrackIdmSessionState,
    ) -> None:
        logger.info(
            "start_session: session={} scene_id={} handover_time_us={} num_logged_objects={}",
            request.session_uuid,
            session_state.scene_id,
            session_state.handover_time_us,
            len(request.logged_object_trajectories),
        )

    def _simulate_session(
        self,
        request: traffic_pb2.TrafficRequest,
        context: grpc.ServicerContext,
        session_state: TrackIdmSessionState,
    ) -> traffic_pb2.TrafficReturn:
        query_ts_us = int(request.time_query_us)
        merge_object_trajectory_updates(
            session_state.closed_loop_trajectories,
            request.object_trajectory_updates,
        )
        if query_ts_us <= session_state.handover_time_us:
            trajectories = session_state.predictor.replay(query_ts_us)
        else:
            try:
                trajectories = session_state.predictor.step(
                    session_state.closed_loop_trajectories, query_ts_us
                ).trajectories
            except TrafficRequestError as exc:
                logger.warning(
                    "simulate rejected: session={} query_ts_us={} reason={}",
                    request.session_uuid,
                    query_ts_us,
                    exc,
                )
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details(str(exc))
                return traffic_pb2.TrafficReturn()
            except Exception as exc:  # noqa: BLE001 - surface as a gRPC status
                logger.exception(
                    "simulate failed: session={} query_ts_us={}",
                    request.session_uuid,
                    query_ts_us,
                )
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(f"simulation step failed: {exc}")
                return traffic_pb2.TrafficReturn()
        return traffic_pb2.TrafficReturn(
            object_trajectory_updates=[
                traffic_pb2.ObjectTrajectoryUpdate(
                    object_id=object_id, trajectory=trajectory_to_grpc(trajectory)
                )
                for object_id, trajectory in trajectories.items()
            ]
        )

    def _log_session_closed(
        self, session_uuid: str, session_state: TrackIdmSessionState
    ) -> None:
        predictor = session_state.predictor
        counters = predictor.mode_counters
        logger.info(
            "close_session: session={} scene_id={} agent_steps replay={} converge={} "
            "idm={} logged_contact_pairs={}",
            session_uuid,
            session_state.scene_id,
            counters[AgentMode.REPLAY],
            counters[AgentMode.CONVERGE],
            counters[AgentMode.IDM],
            len(predictor.logged_contacts),
        )

    @property
    def _minimum_history_length_us(self) -> int:
        # An agent's state is initialised from its logged reference: no history is needed.
        return 0
