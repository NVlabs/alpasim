# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from alpasim_physics.server import PhysicsSimService
from alpasim_utils.scene_artifact_headers import scene_artifact_metadata


def _write_usdz(path: Path, clip_id: str) -> str:
    metadata = {
        "scene_id": clip_id,
        "version_string": "test",
        "training_date": "2026-01-01",
        "dataset_hash": "test-hash",
        "uuid": "test-uuid",
        "is_resumable": False,
        "sensors": {"camera_ids": [], "lidar_ids": []},
        "logger": {},
        "time_range": {"start": 0.0, "end": 1.0},
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("metadata.yaml", yaml.safe_dump(metadata))
    return str(path)


def _context(metadata: tuple[tuple[str, str], ...]) -> SimpleNamespace:
    return SimpleNamespace(invocation_metadata=lambda: metadata)


def test_clip_registers_from_the_request_artifact_path(tmp_path: Path) -> None:
    service = PhysicsSimService()
    artifact_path = _write_usdz(tmp_path / "a.usdz", "clip-A")

    service._register_clip(
        "clip-A", _context(scene_artifact_metadata("clip-A", artifact_path))
    )

    assert service.artifacts["clip-A"].source == artifact_path


def test_artifact_must_hold_the_requested_clip(tmp_path: Path) -> None:
    service = PhysicsSimService()
    artifact_path = _write_usdz(tmp_path / "b.usdz", "clip-B")

    with pytest.raises(ValueError, match="holds clip clip-B, not clip-A"):
        service._register_clip(
            "clip-A", _context(scene_artifact_metadata("clip-A", artifact_path))
        )


def test_request_without_an_artifact_path_is_rejected() -> None:
    with pytest.raises(ValueError, match="x-nre-scene-url"):
        PhysicsSimService()._register_clip("clip-A", _context(()))
