# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import pytest
from alpasim_utils.scene_artifact_headers import (
    artifact_path_from_metadata,
    scene_artifact_metadata,
)


def test_metadata_round_trips_the_artifact_path() -> None:
    metadata = scene_artifact_metadata("clip-A", "/mnt/nre-data/sets/a b/clip-A.usdz")

    assert metadata == (
        ("x-nre-scene-url", "/mnt/nre-data/sets/a b/clip-A.usdz"),
        ("x-nre-scene-id", "clip-A"),
    )
    assert (
        artifact_path_from_metadata(metadata, "clip-A")
        == "/mnt/nre-data/sets/a b/clip-A.usdz"
    )


def test_relative_artifact_path_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be absolute"):
        scene_artifact_metadata("clip-A", "sets/clip-A.usdz")


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ((), "has no x-nre-scene-url header"),
        (scene_artifact_metadata("clip-B", "/sets/clip-B.usdz"), "does not match"),
        (
            (
                ("x-nre-scene-url", "file:///sets/clip-A.usdz"),
                ("x-nre-scene-id", "clip-A"),
            ),
            "must be an absolute path",
        ),
        (
            (
                ("x-nre-scene-url", "sets/clip-A.usdz"),
                ("x-nre-scene-id", "clip-A"),
            ),
            "must be an absolute path",
        ),
    ],
)
def test_servers_reject_metadata_that_does_not_name_a_local_artifact(
    metadata: tuple[tuple[str, str], ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        artifact_path_from_metadata(metadata, "clip-A")
