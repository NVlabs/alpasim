# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
This file implements a gRPC server for the alpasim controller service: a service
that provides a vehicle model and controller simulation environment.
"""

import argparse
import importlib.metadata
import logging
from concurrent import futures
from pathlib import Path
from threading import Lock

from alpasim_controller.mpc_controller import ControllerConfig
from alpasim_controller.system_manager import SystemManager
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2, controller_pb2, controller_pb2_grpc
from alpasim_utils.vehicle_parameters import (
    SingleTrackBicycleModelParameters,
    vehicle_model_parameters_from_grpc,
)
from alpasim_utils.yaml_utils import typed_parse_config
from omegaconf import OmegaConf

import grpc

logger = logging.getLogger(__name__)


def construct_version() -> common_pb2.VersionId:
    response = common_pb2.VersionId(
        version_id=importlib.metadata.version("alpasim_controller"),
        grpc_api_version=API_VERSION_MESSAGE,
        git_hash="n/a",
    )
    return response


class VDCSimService(controller_pb2_grpc.VDCServiceServicer):
    """
    VDCSimService (Vehicle Dynamics and Control) is a gRPC service that interacts with
    a SystemManager backend.
    """

    def __init__(
        self,
        log_dir: str,
        controller_config: ControllerConfig,
    ):
        logger.info(f"VDCServicer initialized logging to: {log_dir}")
        self._backend = SystemManager(log_dir, controller_config)
        self._lock = Lock()

    def get_version(self, request: common_pb2.Empty, context: grpc.ServicerContext):
        return construct_version()

    def start_session(
        self, request: controller_pb2.VDCSessionRequest, context: grpc.ServicerContext
    ):
        logger.info(f"start_session for session_uuid: {request.session_uuid}")
        try:
            vehicle = (
                vehicle_model_parameters_from_grpc(request.vehicle_model_params)
                if request.HasField("vehicle_model_params")
                else None
            )
            if vehicle is not None and not isinstance(
                vehicle, SingleTrackBicycleModelParameters
            ):
                raise ValueError("Controller requires single-track bicycle parameters")
        except ValueError as exc:
            logger.warning(
                "Invalid vehicle parameters for session %s",
                request.session_uuid,
                exc_info=True,
            )
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        with self._lock:
            self._backend.start_session(request.session_uuid, vehicle)
            return common_pb2.SessionRequestStatus()

    def close_session(
        self,
        request: controller_pb2.VDCSessionCloseRequest,
        context: grpc.ServicerContext,
    ):
        logger.info(f"close_session for session_uuid: {request.session_uuid}")
        with self._lock:
            self._backend.close_session(request)
        return common_pb2.Empty()

    def run_controller_and_vehicle(
        self,
        request: controller_pb2.RunControllerAndVehicleModelRequest,
        context: grpc.ServicerContext,
    ):
        logger.debug(
            f"run_controller_and_vehicle called for session_uuid: {request.session_uuid}"
        )
        with self._lock:
            response = self._backend.run_controller_and_vehicle_model(request)
        return response


def serve(
    host: str,
    port: int,
    log_dir: str,
    controller_config: ControllerConfig,
):
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=1),
        options=(("grpc.so_reuseport", 0),),
    )
    controller_pb2_grpc.add_VDCServiceServicer_to_server(
        VDCSimService(log_dir, controller_config=controller_config), server
    )
    address = f"{host}:{port}"
    logger.info(f"Starting server on {address}")
    server.add_insecure_port(address)
    server.start()
    logger.info("Server started")
    server.wait_for_termination()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, help="Port to listen on", default=50051)
    parser.add_argument("--log_dir", type=str, default=".")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to controller YAML config file. If omitted, uses ControllerConfig defaults.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d %(levelname)s:\t%(message)s",
        datefmt="%H:%M:%S",
    )

    if args.config is None:
        controller_config = ControllerConfig()
        logger.info("No --config provided; using ControllerConfig defaults")
    else:
        controller_config = OmegaConf.to_object(
            typed_parse_config(Path(args.config), ControllerConfig)
        )
        logger.info("Loaded controller config from %s", args.config)

    serve(args.host, args.port, args.log_dir, controller_config)
