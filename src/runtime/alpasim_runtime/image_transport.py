# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Image transport profiles negotiated with rollout drivers."""

RAW_IMAGE_TRANSPORT = "experimental/nurec26.11/raw-chw-u8-ipc/v2"


def validate_image_transport(profile: str) -> str:
    if profile not in ("", RAW_IMAGE_TRANSPORT):
        raise ValueError(f"Unsupported image transport profile: {profile!r}")
    return profile
