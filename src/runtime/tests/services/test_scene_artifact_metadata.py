# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Clip-bearing service requests name the clip's USDZ artifact."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from alpasim_grpc.v0.sensorsim_pb2 import AvailableCamerasReturn
from alpasim_runtime.services.physics_service import PhysicsService
from alpasim_runtime.services.sensorsim_service import SensorsimService
from alpasim_runtime.services.service_base import SessionInfo

ARTIFACT_METADATA = (
    ("x-nre-scene-url", "/mnt/nre-data/scenesets/abc/clip-A.usdz"),
    ("x-nre-scene-id", "clip-A"),
)


@pytest.mark.asyncio
async def test_sensorsim_request_names_the_clip_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rpc = AsyncMock(return_value=AvailableCamerasReturn())
    monkeypatch.setattr(
        "alpasim_runtime.services.sensorsim_service.profiled_rpc_call", rpc
    )
    service = SensorsimService(
        "addr:0",
        skip=False,
        camera_catalog=MagicMock(),
        artifact_paths={"clip-A": "/mnt/nre-data/scenesets/abc/clip-A.usdz"},
    )
    service.stub = MagicMock()
    service.session_info = SessionInfo("session", AsyncMock())

    await service.get_available_cameras("clip-A")

    assert rpc.await_args.kwargs["metadata"] == ARTIFACT_METADATA


def test_service_without_the_clip_artifact_fails_loudly() -> None:
    service = PhysicsService("addr:0", artifact_paths={"clip-A": "/scenes/a.usdz"})

    with pytest.raises(KeyError, match="no artifact path for clip-B"):
        service._scene_metadata("clip-B")
