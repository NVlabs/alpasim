# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Timed actuator inputs bypass MPC and retain the physical vehicle model."""

from unittest.mock import Mock

import numpy as np
import pytest
from alpasim_controller.mpc_controller import ControllerConfig
from alpasim_controller.system import create_system
from alpasim_controller.system_manager import SystemManager
from alpasim_controller.vehicle_model import VehicleModel
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import controller_pb2 as controller
from alpasim_plugins.plugins import mpc_controllers
from alpasim_utils.geometry import pose_from_grpc
from alpasim_utils.vehicle_parameters import SingleTrackBicycleModelParameters


def _request(start=0, end=100_000, acceleration=1.0, steering=0.1):
    return controller.RunControllerAndVehicleModelRequest(
        session_uuid="s",
        state=common.StateAtTime(
            timestamp_us=start,
            pose=common.Pose(quat=common.Quat(w=1)),
            state=common.DynamicState(linear_velocity=common.Vec3(x=5)),
        ),
        future_time_us=end,
        actuation_commands=common.ActuationCommands(
            commands=[
                common.ActuationCommand(
                    timestamp_us=t,
                    acceleration_mps2=acceleration,
                    front_steering_angle_rad=steering,
                )
                for t in [start, end]
            ]
        ),
    )


def test_constant_commands_match_vehicle_model_without_creating_mpc(
    tmp_path, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("MPC must not be constructed for actuation commands")

    monkeypatch.setattr("alpasim_controller.system.mpc_controllers.create", forbidden)
    params = SingleTrackBicycleModelParameters(
        wheelbase=3.2, steering_time_constant=0.15
    )
    manager = SystemManager(str(tmp_path), ControllerConfig())
    manager.start_session("s", params)
    manager.start_session("other")
    request = _request()
    request.pose_reporting_interval_us = 25_000
    response = manager.run_controller_and_vehicle_model(request)
    assert [s.timestamp_us for s in response.states] == [
        25_000,
        50_000,
        75_000,
        100_000,
    ]
    assert (
        response.solver_stats.solve_count
        == response.solver_stats.failed_solve_count
        == 0
    )
    model = VehicleModel(np.array([5.0, 0.0]), 0, parameters=params)
    for dt in [
        0.01,
        0.01,
        0.005,
        0.005,
        0.01,
        0.01,
        0.01,
        0.01,
        0.005,
        0.005,
        0.01,
        0.01,
    ]:
        model.advance(np.array([0.1, 1.0]), dt)
    final = response.states[-1]
    assert final.dynamic_state.linear_velocity.x == pytest.approx(model.state[3])
    assert final.pose_local_to_rig.vec.x == pytest.approx(model.state[0], abs=1e-5)
    assert final.pose_local_to_rig.vec.y == pytest.approx(model.state[1], abs=1e-5)
    assert final.pose_local_to_rig.quat.z > 0
    assert manager.get_controller_status("s") == "direct_actuation"
    request.session_uuid = "other"
    other = manager.run_controller_and_vehicle_model(request)
    assert other.states[-1].pose_local_to_rig.quat.z != pytest.approx(
        final.pose_local_to_rig.quat.z
    )


def test_first_actuation_step_responds_from_recorded_handoff_state(tmp_path):
    request = _request(end=10_000, acceleration=-2.0, steering=-0.1)
    request.coerce_dynamic_state = True
    request.state.state.angular_velocity.z = 0.3
    request.state.state.linear_acceleration.x = 1.0
    config = ControllerConfig()
    system = create_system(str(tmp_path / "handoff.csv"), request.state, config)
    system.run_controller_and_vehicle_model(request)

    vehicle = config.default_vehicle
    initial_steering = np.arctan(0.3 * vehicle.wheelbase / 5.0)
    expected_steering = -0.1 + (initial_steering + 0.1) * np.exp(
        -0.01 / vehicle.steering_time_constant
    )
    expected_acceleration = -2.0 + 3.0 * np.exp(
        -0.01 / vehicle.acceleration_time_constant
    )
    np.testing.assert_allclose(system.current_control_input, [-0.1, -2.0])
    np.testing.assert_allclose(
        system._vehicle_model.state[6:8], [expected_steering, expected_acceleration]
    )


def test_reported_acceleration_matches_the_motion_in_a_turn(tmp_path):
    """The second difference of the reported positions is the reference."""
    dt_us = 50_000
    request = _request(end=2_000_000, acceleration=1.0, steering=0.2)
    request.pose_reporting_interval_us = dt_us
    system = create_system(str(tmp_path / "s.csv"), request.state, ControllerConfig())
    states = system.run_controller_and_vehicle_model(request).states

    poses = [pose_from_grpc(s.pose_local_to_rig) for s in states]
    yaw = np.array([pose.yaw() for pose in poses[1:-1]])
    x_local, y_local = (
        np.diff([pose.vec3[:2] for pose in poses], n=2, axis=0) / (dt_us * 1e-6) ** 2
    ).T
    expected = np.stack(
        [
            np.cos(yaw) * x_local + np.sin(yaw) * y_local,
            -np.sin(yaw) * x_local + np.cos(yaw) * y_local,
        ],
        axis=1,
    )
    accelerations = [s.dynamic_state.linear_acceleration for s in states[1:-1]]
    reported = np.array([[a.x, a.y] for a in accelerations])

    # The first second contains the actuator and yaw transients.
    assert expected[20:, 1].min() > 2.0
    np.testing.assert_allclose(reported[20:], expected[20:], atol=0.02)


def test_commands_are_interpolated_at_midpoints_and_split_at_knots(
    tmp_path, monkeypatch
):
    request = _request(end=35_000, steering=0, acceleration=0)
    request.actuation_commands.commands.insert(
        1,
        common.ActuationCommand(
            timestamp_us=15_000, acceleration_mps2=3, front_steering_angle_rad=0.15
        ),
    )
    system = create_system(str(tmp_path / "s.csv"), request.state, ControllerConfig())
    actual = []
    advance = system._vehicle_model.advance

    def record(command, dt):
        actual.append((command.copy(), dt))
        return advance(command, dt)

    monkeypatch.setattr(system._vehicle_model, "advance", record)
    system.run_controller_and_vehicle_model(request)
    mids = [5_000, 12_500, 17_500, 25_000, 32_500]
    np.testing.assert_allclose(
        np.stack([u for u, _ in actual]),
        np.stack(
            [
                np.interp(mids, [0, 15_000, 35_000], [0, 0.15, 0]),
                np.interp(mids, [0, 15_000, 35_000], [0, 3, 0]),
            ],
            axis=1,
        ),
    )
    assert sum(dt for _, dt in actual) == pytest.approx(0.035)


@pytest.mark.parametrize(
    "kind",
    ["empty", "single", "duplicate", "reverse", "nan", "infinite", "late", "expired"],
)
def test_invalid_actuation_is_rejected_without_advancing_state(tmp_path, kind):
    request = _request()
    samples = request.actuation_commands.commands
    if kind == "empty":
        del samples[:]
    elif kind == "single":
        del samples[1:]
    elif kind == "duplicate":
        samples[1].timestamp_us = samples[0].timestamp_us
    elif kind == "reverse":
        samples[0].timestamp_us = samples[1].timestamp_us + 1
    elif kind == "nan":
        samples[1].acceleration_mps2 = float("nan")
    elif kind == "infinite":
        samples[1].front_steering_angle_rad = float("inf")
    elif kind == "late":
        samples[0].timestamp_us = 1
    else:
        samples[1].timestamp_us -= 1
    system = create_system(str(tmp_path / "s.csv"), request.state, ControllerConfig())
    with pytest.raises(ValueError):
        system.run_controller_and_vehicle_model(request)
    assert system._timestamp_us == 0


@pytest.mark.parametrize("session_vehicle", [False, True])
def test_command_types_can_switch_within_a_session(
    tmp_path, monkeypatch, session_vehicle
):
    request = _request(end=50_000)
    create_mpc = Mock(wraps=mpc_controllers.create)
    monkeypatch.setattr(mpc_controllers, "create", create_mpc)
    plant = SingleTrackBicycleModelParameters(wheelbase=3.2)
    system = create_system(
        str(tmp_path / "s.csv"),
        request.state,
        ControllerConfig(
            default_vehicle=(
                SingleTrackBicycleModelParameters() if session_vehicle else plant
            )
        ),
        plant if session_vehicle else None,
    )
    first = system.run_controller_and_vehicle_model(request).states[-1]
    request.state.CopyFrom(
        common.StateAtTime(
            timestamp_us=first.timestamp_us,
            pose=first.pose_local_to_rig,
            state=first.dynamic_state,
        )
    )
    request.future_time_us = 100_000
    request.planned_trajectory_in_rig.CopyFrom(
        common.Trajectory(
            poses=[
                common.PoseAtTime(
                    timestamp_us=t,
                    pose=common.Pose(
                        vec=common.Vec3(x=(t - 50_000) / 200_000), quat=common.Quat(w=1)
                    ),
                )
                for t in [50_000, 100_000, 200_000]
            ]
        )
    )
    response = system.run_controller_and_vehicle_model(request)
    assert (
        create_mpc.call_args.kwargs["vehicle_params"]
        is system._vehicle_model.parameters
    )
    assert system._vehicle_model.parameters == plant
    assert response.solver_stats.solve_count == 1
    state = response.states[-1]
    direct = _request(100_000, 200_000)
    direct.state.CopyFrom(
        common.StateAtTime(
            timestamp_us=state.timestamp_us,
            pose=state.pose_local_to_rig,
            state=state.dynamic_state,
        )
    )
    assert system.run_controller_and_vehicle_model(direct).solver_stats.solve_count == 0
