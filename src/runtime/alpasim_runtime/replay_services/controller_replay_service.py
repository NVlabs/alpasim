# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
Controller (VDC) replay service implementation.
"""

from __future__ import annotations

import logging
from typing import Any

from alpasim_grpc.v0 import controller_pb2_grpc
from alpasim_runtime.replay_services.asl_reader import ASLReader

import grpc

from .base_replay_servicer import BaseReplayServicer

logger = logging.getLogger(__name__)


class ControllerReplayService(
    BaseReplayServicer, controller_pb2_grpc.VDCServiceServicer
):
    """Replay recorded VDC session and propagation requests."""

    def __init__(self, asl_reader: ASLReader):
        super().__init__(asl_reader, "controller")

    def start_session(self, request: Any, context: grpc.ServicerContext) -> Any:
        # Older ASLs only recorded propagation requests.
        if self.asl_reader.get_exchanges("controller", "start_session"):
            self.validate_request("start_session", request, context)
        return self.track_session(request.session_uuid, "open", context)

    def run_controller_and_vehicle(
        self, request: Any, context: grpc.ServicerContext
    ) -> Any:
        """Return recorded propagated poses"""
        return self.validate_request("run_controller_and_vehicle", request, context)
