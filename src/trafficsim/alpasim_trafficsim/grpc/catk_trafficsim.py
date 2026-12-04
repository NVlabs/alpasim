# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from concurrent import futures
from pathlib import Path

import hydra
from alpasim_grpc.v0 import traffic_pb2_grpc
from alpasim_trafficsim.grpc.config import (
    TrafficServerConfig,
    resolve_traffic_server_config,
)
from alpasim_trafficsim.grpc.factory import build_servicer
from loguru import logger
from omegaconf import DictConfig

import grpc


def serve(cfg: TrafficServerConfig) -> grpc.Server:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=cfg.server.max_workers))
    servicer = build_servicer(server, cfg)
    traffic_pb2_grpc.add_TrafficServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"{cfg.server.host}:{cfg.server.port}")
    logger.info(
        "Starting {} traffic gRPC server on {}:{}",
        cfg.model,
        cfg.server.host,
        cfg.server.port,
    )
    server.start()
    server.wait_for_termination()
    return server


@hydra.main(version_base=None, config_path="../config", config_name="server")
def main(hydra_cfg: DictConfig) -> None:
    cfg = resolve_traffic_server_config(hydra_cfg)

    log_file_str = cfg.server.log_file
    if log_file_str is not None:
        log_path = Path(log_file_str)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(log_path, enqueue=True)

    serve(cfg)


if __name__ == "__main__":
    main()
