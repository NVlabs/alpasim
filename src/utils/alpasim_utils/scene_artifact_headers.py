# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""gRPC metadata that names the USDZ artifact of the clip a request is about.

The runtime sends these headers with every clip-bearing request, so the renderer,
physics and traffic services load each clip on first use instead of scanning the
whole sceneset at startup. The header names are NRE's on-demand scene
registration headers; the AlpaSim services use the same pair.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

SCENE_URL_HEADER = "x-nre-scene-url"
SCENE_ID_HEADER = "x-nre-scene-id"


def scene_artifact_metadata(
    clip_id: str, artifact_path: str
) -> tuple[tuple[str, str], ...]:
    """Return the request metadata that names ``artifact_path`` as ``clip_id``'s artifact."""
    path = Path(artifact_path)
    if not path.is_absolute():
        raise ValueError(
            f"Artifact path for {clip_id} must be absolute: {artifact_path}"
        )
    return ((SCENE_URL_HEADER, str(path)), (SCENE_ID_HEADER, clip_id))


def artifact_path_from_metadata(
    invocation_metadata: Iterable[tuple[str, str | bytes]] | None, clip_id: str
) -> str:
    """Return the local artifact path a request names for ``clip_id``.

    Raises:
        ValueError: The headers are missing, name another clip, or the scene URL is
            not an absolute path.
    """
    headers = {key: value for key, value in invocation_metadata or ()}
    scene_url = headers.get(SCENE_URL_HEADER)
    if scene_url is None:
        raise ValueError(
            f"Request for {clip_id} has no {SCENE_URL_HEADER} header; "
            "the runtime must name each clip's artifact"
        )
    if headers.get(SCENE_ID_HEADER) != clip_id:
        raise ValueError(
            f"{SCENE_ID_HEADER}={headers.get(SCENE_ID_HEADER)!r} does not match the "
            f"requested clip {clip_id!r}"
        )
    if isinstance(scene_url, bytes):
        scene_url = scene_url.decode()
    if not Path(scene_url).is_absolute():
        raise ValueError(
            f"{SCENE_URL_HEADER} must be an absolute path, got {scene_url!r}"
        )
    return scene_url
