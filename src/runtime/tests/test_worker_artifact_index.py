# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Runtime workers reuse the parent's artifact index instead of rescanning."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
import yaml
from alpasim_runtime.data_source_loader import (
    ArtifactDataSourceProvider,
    DataSourceLoader,
)
from alpasim_runtime.errors import UnknownClipError


def _write_usdz(path: Path, clip_id: str) -> None:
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


def test_worker_loader_from_the_parent_index_reads_no_artifact(tmp_path: Path) -> None:
    _write_usdz(tmp_path / "a.usdz", "clip-A")
    parent = DataSourceLoader(
        ArtifactDataSourceProvider.from_path(tmp_path, smooth_trajectories=False)
    )

    # The worker's index names a path that does not exist: building the loader
    # must not open it.
    index = {**parent.artifact_paths, "clip-B": str(tmp_path / "missing.usdz")}
    worker = DataSourceLoader(
        ArtifactDataSourceProvider(index, None, smooth_trajectories=False)
    )

    assert parent.artifact_paths == {"clip-A": str(tmp_path / "a.usdz")}
    assert worker.source_ids == {"clip-A", "clip-B"}
    assert worker.artifact_path("clip-B") == str(tmp_path / "missing.usdz")
    assert worker.get_data_source("clip-A").scene_id == "clip-A"
    with pytest.raises(UnknownClipError):
        worker.artifact_path("clip-C")
    with pytest.raises(RuntimeError, match="without metadata"):
        worker.data_source_infos
