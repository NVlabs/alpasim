# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Canonical image-reference wire contract; no CUDA allocation is performed."""

import struct

from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import egodriver_pb2 as ego
from alpasim_grpc.v0 import logging_pb2


def test_inline_image_wire_is_unchanged() -> None:
    image = ego.RolloutCameraImage.CameraImage(
        frame_start_us=11, frame_end_us=12, image_bytes=b"jpeg", logical_id="front"
    )
    expected = (
        b"\x11"
        + struct.pack("<Q", 11)
        + b"\x19"
        + struct.pack("<Q", 12)
        + b"\x22\x04jpeg\x2a\x05front"
    )
    assert image.SerializeToString(deterministic=True) == expected
    assert not image.HasField("image_reference")


def test_reference_is_an_owned_typed_metadata_field_in_original_log() -> None:
    reference = common.CameraBufferLease(ipc_session_id="pool", buffer_id=0, render_id=1)
    request = ego.RolloutCameraImage(session_uuid="session")
    request.camera_image.CopyFrom(
        ego.RolloutCameraImage.CameraImage(
            frame_start_us=11,
            frame_end_us=12,
            logical_id="front",
            image_reference=reference,
        )
    )
    log = logging_pb2.LogEntry(driver_camera_image=request)
    wire = log.SerializeToString(deterministic=True)
    reference.render_id = 2
    restored = logging_pb2.LogEntry.FromString(wire).driver_camera_image
    assert not restored.camera_image.image_bytes
    assert restored.camera_image.image_reference == common.CameraBufferLease(
        ipc_session_id="pool", buffer_id=0, render_id=1
    )
    assert restored.SerializeToString(deterministic=True) == request.SerializeToString(
        deterministic=True
    )
