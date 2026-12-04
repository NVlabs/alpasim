# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from alpasim_utils import artifact as artifact_module
from alpasim_utils.artifact import Artifact
from trajdata.maps import VectorMap
from trajdata.maps.vec_map_elements import Polyline, RoadLane


def _artifact_with_metadata(path) -> Artifact:
    artifact = Artifact(source=str(path))
    artifact._metadata = SimpleNamespace(scene_id="clipgt-test")
    return artifact


def _write_usdz_with_scene_id(path, scene_id: str) -> None:
    """Write a USDZ whose metadata is the test artifact's, with another scene ID."""
    with zipfile.ZipFile("tests/data/no_map_artifact/artifact_no_map.usdz") as source:
        metadata = yaml.safe_load(source.read("metadata.yaml"))
    metadata["scene_id"] = scene_id
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("metadata.yaml", yaml.safe_dump(metadata))


def _write_map_directory(archive: zipfile.ZipFile, directory: str) -> None:
    archive.writestr(f"{directory}/lane.parquet", b"")


def _add_test_lane(vector_map: VectorMap) -> None:
    vector_map.add_map_element(
        RoadLane(
            id="lane_0",
            center=Polyline(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
        )
    )


def test_artifact_no_map():
    usdz_file = "tests/data/no_map_artifact/artifact_no_map.usdz"
    artifact = Artifact(source=usdz_file)

    # expect that the map is None (no exceptions)
    assert artifact.map is None
    assert artifact.map_source is None


def test_xodr_artifact():
    usdz_file = "tests/data/xodr_artifact/026d6a39-bd8f-4175-bc61-fe50ed0403a3.usdz"
    artifact = Artifact(source=usdz_file)

    # expect that the map is not None (no exceptions)
    assert artifact.map is not None
    assert artifact.map_source == "xodr"
    assert (
        artifact.map.map_id
        == "alpasim_usdz:clipgt-026d6a39-bd8f-4175-bc61-fe50ed0403a3"
    )


def test_loads_fastmap_directory(tmp_path, monkeypatch) -> None:
    path = tmp_path / "artifact.usdz"
    with zipfile.ZipFile(path, "w") as archive:
        _write_map_directory(archive, "fastmap")

    loaded_roots = []

    def populate(vector_map, map_root):
        loaded_roots.append(map_root)
        _add_test_lane(vector_map)

    monkeypatch.setattr(artifact_module, "populate_vector_map", populate)
    artifact = _artifact_with_metadata(path)

    with zipfile.ZipFile(path) as archive:
        vector_map = artifact._load_parquet_map(archive, "fastmap")

    assert vector_map is not None
    assert vector_map.map_id == "alpasim_usdz:clipgt-test"
    assert len(loaded_roots) == 1
    assert loaded_roots[0].endswith("/fastmap")


def test_fastmap_precedes_xodr_and_snaps_to_ground(tmp_path, monkeypatch) -> None:
    path = tmp_path / "artifact.usdz"
    with zipfile.ZipFile(path, "w"):
        pass
    artifact = _artifact_with_metadata(path)
    calls = []

    def load_parquet(_archive, directory):
        calls.append(directory)
        if directory == "fastmap":
            return VectorMap(map_id="alpasim_usdz:clipgt-test")
        return None

    monkeypatch.setattr(artifact, "_load_parquet_map", load_parquet)
    monkeypatch.setattr(
        artifact,
        "_load_xodr_map",
        lambda _archive: pytest.fail("XODR should not be loaded"),
    )
    monkeypatch.setattr(artifact, "_snap_map_z", lambda: calls.append("snap"))
    monkeypatch.setattr(artifact, "_finalize_map", lambda: None)

    assert artifact.map is not None
    assert calls == ["map_data", "clipgt", "fastmap", "snap"]
    assert artifact.map_source == "fastmap"


def test_complete_map_data_precedes_fastmap(tmp_path, monkeypatch) -> None:
    path = tmp_path / "artifact.usdz"
    with zipfile.ZipFile(path, "w"):
        pass
    artifact = _artifact_with_metadata(path)
    calls = []

    def load_parquet(_archive, directory):
        calls.append(directory)
        return VectorMap(map_id="alpasim_usdz:clipgt-test")

    monkeypatch.setattr(artifact, "_load_parquet_map", load_parquet)
    monkeypatch.setattr(
        artifact,
        "_snap_map_z",
        lambda: pytest.fail("preferred map must not be ground-snapped"),
    )
    monkeypatch.setattr(artifact, "_finalize_map", lambda: None)

    assert artifact.map is not None
    assert calls == ["map_data"]
    assert artifact.map_source == "map_data"


def test_failed_map_source_does_not_leak_partial_state(tmp_path, monkeypatch) -> None:
    path = tmp_path / "artifact.usdz"
    with zipfile.ZipFile(path, "w") as archive:
        _write_map_directory(archive, "map_data")
        _write_map_directory(archive, "clipgt")
    artifact = _artifact_with_metadata(path)

    def populate(vector_map, map_root):
        if map_root.endswith("/map_data"):
            vector_map.failed_source_marker = True
            raise ValueError("broken map")
        _add_test_lane(vector_map)

    monkeypatch.setattr(artifact_module, "populate_vector_map", populate)
    monkeypatch.setattr(artifact, "_finalize_map", lambda: None)

    vector_map = artifact.map

    assert vector_map is not None
    assert not hasattr(vector_map, "failed_source_marker")
    assert artifact.map_source == "clipgt"


def test_empty_map_source_falls_back_to_fastmap(tmp_path, monkeypatch) -> None:
    path = tmp_path / "artifact.usdz"
    with zipfile.ZipFile(path, "w") as archive:
        _write_map_directory(archive, "map_data")
        _write_map_directory(archive, "fastmap")
    artifact = _artifact_with_metadata(path)
    calls = []

    def populate(vector_map, map_root):
        calls.append(map_root.rsplit("/", 1)[-1])
        if map_root.endswith("/fastmap"):
            _add_test_lane(vector_map)

    monkeypatch.setattr(artifact_module, "populate_vector_map", populate)
    monkeypatch.setattr(artifact, "_snap_map_z", lambda: calls.append("snap"))
    monkeypatch.setattr(artifact, "_finalize_map", lambda: None)

    assert artifact.map is not None
    assert calls == ["map_data", "fastmap", "snap"]
    assert artifact.map_source == "fastmap"


def test_fastmap_requires_ground_mesh(tmp_path) -> None:
    path = tmp_path / "artifact.usdz"
    with zipfile.ZipFile(path, "w"):
        pass
    artifact = _artifact_with_metadata(path)
    artifact._map = VectorMap(map_id="alpasim_usdz:clipgt-test")

    with pytest.raises(KeyError, match=r"mesh_ground\.ply"):
        artifact._snap_map_z()


def test_discover_from_glob_maps_each_scene_id_to_its_artifact(tmp_path) -> None:
    paths = {
        f"clipgt-{index}": tmp_path / f"suite-{index % 3}" / f"{index}.usdz"
        for index in range(70)
    }
    for scene_id, path in paths.items():
        _write_usdz_with_scene_id(path, scene_id)

    artifacts = Artifact.discover_from_glob(str(tmp_path / "**/*.usdz"))

    assert {scene_id: artifact.source for scene_id, artifact in artifacts.items()} == {
        scene_id: str(path) for scene_id, path in paths.items()
    }


def test_discover_from_glob_rejects_duplicate_clip_ids(tmp_path) -> None:
    for index in range(40):
        _write_usdz_with_scene_id(tmp_path / f"{index}.usdz", f"clipgt-{index}")
    _write_usdz_with_scene_id(tmp_path / "copy" / "7.usdz", "clipgt-7")

    with pytest.raises(AssertionError, match="Duplicate clip IDs") as error:
        Artifact.discover_from_glob(str(tmp_path / "**/*.usdz"))

    assert str(tmp_path / "7.usdz") in str(error.value)
    assert str(tmp_path / "copy" / "7.usdz") in str(error.value)


def test_discover_from_glob_raises_for_usdz_without_metadata(tmp_path) -> None:
    for index in range(40):
        _write_usdz_with_scene_id(tmp_path / f"{index}.usdz", f"clipgt-{index}")
    with zipfile.ZipFile(tmp_path / "broken.usdz", "w"):
        pass

    with pytest.raises(KeyError, match=r"metadata\.yaml"):
        Artifact.discover_from_glob(str(tmp_path / "*.usdz"))
