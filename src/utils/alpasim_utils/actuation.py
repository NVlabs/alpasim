# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Validation shared by driver and controller actuation boundaries."""

import math

from alpasim_grpc.v0.common_pb2 import ActuationCommands


def validate_actuation_commands(
    sequence: ActuationCommands, start_us: int, end_us: int
) -> None:
    """Require finite, ordered samples covering an entire propagation interval."""
    samples = sequence.commands
    if len(samples) < 2:
        raise ValueError("Actuation commands require at least two timestamped samples")
    for i, sample in enumerate(samples):
        if not (
            math.isfinite(sample.acceleration_mps2)
            and math.isfinite(sample.front_steering_angle_rad)
        ):
            raise ValueError("Actuation commands must be finite")
        if i and sample.timestamp_us <= samples[i - 1].timestamp_us:
            raise ValueError("Actuation timestamps must be strictly increasing")
    if start_us > end_us or not (
        samples[0].timestamp_us <= start_us <= end_us <= samples[-1].timestamp_us
    ):
        raise ValueError(
            f"Actuation commands [{samples[0].timestamp_us}, {samples[-1].timestamp_us}] "
            f"do not cover requested interval [{start_us}, {end_us}]"
        )
