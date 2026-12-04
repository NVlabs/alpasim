# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Camera calibration transforms shared by runtime and image consumers."""

import numpy as np
from alpasim_grpc.v0 import sensorsim_pb2


def scale_ftheta_intrinsics(
    intrinsics: sensorsim_pb2.FthetaCameraParam,
    native_resolution_hw: tuple[int, int],
    target_resolution_hw: tuple[int, int],
) -> sensorsim_pb2.FthetaCameraParam:
    """Copy F-theta calibration to a resized image, preserving projected rays.

    Scale the radial polynomials vertically and encode the remaining horizontal
    scale in linear C/D, so nonuniform image resizing scales each pixel axis
    independently. Preserve the camera's polynomial direction and field of view.

    Args:
        intrinsics: Calibration at the native image size.
        native_resolution_hw: Native height and width in pixels.
        target_resolution_hw: Resized height and width in pixels.

    Returns:
        Rescaled calibration. The input remains intact.
    """
    if min(*native_resolution_hw, *target_resolution_hw) <= 0:
        raise ValueError("Camera resolutions must be positive")
    native_h, native_w = native_resolution_hw
    target_h, target_w = target_resolution_hw
    scale_x = target_w / native_w
    scale_y = target_h / native_h

    scaled = sensorsim_pb2.FthetaCameraParam()
    scaled.CopyFrom(intrinsics)
    scaled.principal_point_x *= scale_x
    scaled.principal_point_y *= scale_y
    scaled.angle_to_pixeldist_poly[:] = (
        np.asarray(intrinsics.angle_to_pixeldist_poly) * scale_y
    ).tolist()
    powers = scale_y ** np.arange(len(intrinsics.pixeldist_to_angle_poly))
    scaled.pixeldist_to_angle_poly[:] = (
        np.asarray(intrinsics.pixeldist_to_angle_poly) / powers
    ).tolist()
    linear = intrinsics.linear_cde
    scaled.linear_cde.linear_c = (
        (linear.linear_c if intrinsics.HasField("linear_cde") else 1.0)
        * scale_x
        / scale_y
    )
    scaled.linear_cde.linear_d = linear.linear_d * scale_x / scale_y
    scaled.linear_cde.linear_e = linear.linear_e
    return scaled
