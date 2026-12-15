# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Physical parameters of the simulated ego vehicle."""

import math
from dataclasses import dataclass

from alpasim_grpc.v0.common_pb2 import SingleTrackBicycleModelParams, VehicleModelParams


class VehicleModelParameters:
    """Physical calibration for a vehicle model."""


@dataclass
class SingleTrackBicycleModelParameters(VehicleModelParameters):
    """Single-track bicycle model parameters with Ford Fusion defaults."""

    mass: float = 2014.4  # Mass [kg]
    inertia: float = 3414.2  # Moment of inertia around z-axis [kg*m^2]
    l_rig_to_cg: float = 1.59  # Distance from rear wheel to CoG [m]
    wheelbase: float = 2.85  # Wheelbase [m]
    front_cornering_stiffness: float = 93534.5  # Front cornering stiffness [N/rad]
    rear_cornering_stiffness: float = 176162.1  # Rear cornering stiffness [N/rad]
    steering_time_constant: float = 0.1  # Steering response time constant [s]
    acceleration_time_constant: float = 0.1  # Accel response time constant [s]

    def __post_init__(self) -> None:
        for name in (
            "mass",
            "inertia",
            "wheelbase",
            "front_cornering_stiffness",
            "rear_cornering_stiffness",
            "steering_time_constant",
            "acceleration_time_constant",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"Vehicle parameter {name} must be finite and positive"
                )
        if not 0 <= self.l_rig_to_cg <= self.wheelbase:
            raise ValueError("Vehicle CG must lie between the rear and front axles")

    def to_grpc(self) -> VehicleModelParams:
        """Serialize the parameters for driver and controller sessions."""
        return VehicleModelParams(
            single_track_bicycle=SingleTrackBicycleModelParams(
                mass_kg=self.mass,
                yaw_inertia_kg_m2=self.inertia,
                rig_to_cg_m=self.l_rig_to_cg,
                wheelbase_m=self.wheelbase,
                front_cornering_stiffness_n_per_rad=self.front_cornering_stiffness,
                rear_cornering_stiffness_n_per_rad=self.rear_cornering_stiffness,
                steering_time_constant_s=self.steering_time_constant,
                acceleration_time_constant_s=self.acceleration_time_constant,
            )
        )


def vehicle_model_parameters_from_grpc(
    message: VehicleModelParams,
) -> VehicleModelParameters:
    """Decode the vehicle model selected by a session request."""
    if message.WhichOneof("model") != "single_track_bicycle":
        raise ValueError("Unsupported or empty vehicle_model_params")
    bicycle = message.single_track_bicycle
    return SingleTrackBicycleModelParameters(
        mass=bicycle.mass_kg,
        inertia=bicycle.yaw_inertia_kg_m2,
        l_rig_to_cg=bicycle.rig_to_cg_m,
        wheelbase=bicycle.wheelbase_m,
        front_cornering_stiffness=bicycle.front_cornering_stiffness_n_per_rad,
        rear_cornering_stiffness=bicycle.rear_cornering_stiffness_n_per_rad,
        steering_time_constant=bicycle.steering_time_constant_s,
        acceleration_time_constant=bicycle.acceleration_time_constant_s,
    )
