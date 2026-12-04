# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The traffic model switch: the servicer of the configured model."""

from __future__ import annotations

from alpasim_trafficsim.grpc.config import TRAFFIC_MODELS, TrafficServerConfig
from alpasim_trafficsim.grpc.servicer import TrafficServiceServicer
from alpasim_trafficsim.grpc.track_idm_servicer import TrackIdmTrafficServicer

import grpc


def build_servicer(
    server: grpc.Server | None, cfg: TrafficServerConfig
) -> TrafficServiceServicer:
    """The servicer of the configured traffic model."""
    if cfg.model == "catk":
        if cfg.catk is None:
            raise ValueError("model=catk requires the catk config block")
        # CATK's SMART stack needs the PyG compiled extensions that only the
        # service image ships, so it is imported only when CATK is selected.
        from alpasim_trafficsim.grpc.catk_servicer import CatkTrafficServicer

        return CatkTrafficServicer(server, catk_config=cfg.catk)
    if cfg.model == "track_idm":
        if cfg.track_idm is None:
            raise ValueError("model=track_idm requires the track_idm config block")
        return TrackIdmTrafficServicer(server, config=cfg.track_idm)
    raise ValueError(f"model must be one of {TRAFFIC_MODELS}, got {cfg.model!r}")
