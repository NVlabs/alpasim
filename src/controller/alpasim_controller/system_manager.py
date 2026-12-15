# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""SystemManager - manages multiple systems, each with vehicle dynamics and controller
"""

import logging

import numpy as np
from alpasim_controller.mpc_controller import ControllerConfig
from alpasim_controller.system import System, create_system
from alpasim_grpc.v0 import common_pb2, controller_pb2
from alpasim_utils.vehicle_parameters import SingleTrackBicycleModelParameters


class SystemManager:
    """Manages vehicle dynamics and control systems for active sessions."""

    def __init__(self, log_dir: str, config: ControllerConfig):
        """Initialize the session manager.

        Args:
            log_dir: Directory for per-session controller CSV logs.
            config: Shared MPC settings and the default vehicle parameters used
                when a session omits its own.
        """
        self._config = config
        self._log_dir = log_dir
        # Registered sessions (session_uuid -> parameters until first propagation, then System)
        self._sessions: dict[str, System | SingleTrackBicycleModelParameters] = {}

    def start_session(
        self,
        session_uuid: str,
        vehicle: SingleTrackBicycleModelParameters | None = None,
    ) -> None:
        """Register a new session.

        The actual System is created lazily on the first run_controller_and_vehicle
        call, since that provides the initial state needed for initialization.
        """
        if session_uuid in self._sessions:
            raise KeyError(f"Session {session_uuid} already exists")
        logging.info(f"Registering session: {session_uuid}")
        self._sessions[session_uuid] = (
            vehicle if vehicle is not None else self._config.default_vehicle
        )

    def close_session(
        self, request: controller_pb2.VDCSessionCloseRequest
    ) -> common_pb2.Empty:
        """Close a session and remove its System."""
        session_uuid = request.session_uuid
        if session_uuid not in self._sessions:
            raise KeyError(f"Session {session_uuid} does not exist")

        system = self._sessions[session_uuid]
        if isinstance(system, System):
            logging.info(f"Closing session: {session_uuid}")
        else:
            logging.warning(
                f"Closing session: {session_uuid} (was registered but never used)"
            )
        del self._sessions[session_uuid]
        return common_pb2.Empty()

    def _create_system(
        self,
        session_uuid: str,
        state: common_pb2.StateAtTime,
        vehicle: SingleTrackBicycleModelParameters,
    ) -> System:
        """Create a new System for a session."""
        logging.info(
            f"Creating vehicle system for session_uuid: {session_uuid} "
            f"(trajectory MPC backend: {self._config.mpc_implementation})"
        )
        system = create_system(
            log_file=f"{self._log_dir}/alpasim_controller_{session_uuid}.csv",
            initial_state=state,
            controller_config=self._config,
            vehicle_parameters=vehicle,
        )
        self._sessions[session_uuid] = system
        return system

    def run_controller_and_vehicle_model(
        self, request: controller_pb2.RunControllerAndVehicleModelRequest
    ) -> controller_pb2.RunControllerAndVehicleModelResponse:
        """Run the controller and vehicle model for a request."""
        session_uuid = request.session_uuid
        logging.debug(
            f"run_controller_and_vehicle called for session_uuid: {session_uuid}"
        )

        if session_uuid not in self._sessions:
            raise KeyError(
                f"Session {session_uuid} does not exist. "
                "Call start_session before run_controller_and_vehicle."
            )

        system = self._sessions[session_uuid]
        if isinstance(system, SingleTrackBicycleModelParameters):
            # First call for this session - create the system now
            system = self._create_system(session_uuid, request.state, system)

        return system.run_controller_and_vehicle_model(request)

    def get_control_input(self, session_uuid: str) -> np.ndarray:
        """Return the latest control command for a live session."""
        if session_uuid not in self._sessions:
            raise KeyError(f"Session {session_uuid} does not exist")
        system = self._sessions[session_uuid]
        if isinstance(system, SingleTrackBicycleModelParameters):
            raise ValueError(f"Session {session_uuid} has not run yet")
        return system.current_control_input

    def get_controller_status(self, session_uuid: str) -> str:
        """Return the latest controller solve status for a live session."""
        if session_uuid not in self._sessions:
            raise KeyError(f"Session {session_uuid} does not exist")
        system = self._sessions[session_uuid]
        if isinstance(system, SingleTrackBicycleModelParameters):
            raise ValueError(f"Session {session_uuid} has not run yet")
        return system.last_controller_status
