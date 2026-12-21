# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Vehicle simulation with trajectory MPC or interpolated actuator commands.

This module provides the System class which handles:
- Trajectory management and coordinate transforms
- Vehicle model simulation
- gRPC request/response handling
- Logging

Trajectory commands create a pluggable MPC on demand. Actuation commands bypass
MPC and drive the same vehicle model with linearly interpolated actuator setpoints.
"""

import logging
from collections.abc import Callable

import numpy as np
from alpasim_controller.mpc_controller import (
    ControllerConfig,
    ControllerInput,
    MPCController,
)
from alpasim_controller.vehicle_model import VehicleModel
from alpasim_grpc.v0 import common_pb2, controller_pb2
from alpasim_plugins.plugins import mpc_controllers
from alpasim_utils.actuation import validate_actuation_commands
from alpasim_utils.geometry import (
    Pose,
    Trajectory,
    pose_from_grpc,
    pose_to_grpc,
    trajectory_from_grpc,
)
from alpasim_utils.vehicle_parameters import SingleTrackBicycleModelParameters

__all__ = ["System", "VehicleModel", "create_system"]


class System:
    """Vehicle simulation system vehicle model and controller."""

    def __init__(
        self,
        log_file: str,
        initial_state_grpc: common_pb2.StateAtTime,
        controller_factory: Callable[[], MPCController],
        vehicle_parameters: SingleTrackBicycleModelParameters | None = None,
    ):
        """Initialize the vehicle model; instantiate MPC only for trajectory input.

        Args:
            log_file: Path to CSV log file
            initial_state_grpc: Initial vehicle state from gRPC
            controller_factory: Creates the MPC on the first trajectory request.
            vehicle_parameters: Physical parameters of this session.
        """
        self._timestamp_us = initial_state_grpc.timestamp_us
        self._reference_trajectory = None
        initial_pose = pose_from_grpc(initial_state_grpc.pose)
        self._trajectory = Trajectory.from_poses(
            timestamps=np.array([initial_state_grpc.timestamp_us], dtype=np.uint64),
            poses=[initial_pose],
        )

        self._vehicle_model = VehicleModel(
            initial_velocity=np.array(
                [
                    initial_state_grpc.state.linear_velocity.x,
                    initial_state_grpc.state.linear_velocity.y,
                ]
            ),
            initial_yaw_rate=initial_state_grpc.state.angular_velocity.z,
            parameters=vehicle_parameters,
        )
        self._controller: MPCController | None = None
        self._controller_factory = controller_factory
        self._actuation_mode = False

        self._log_file_handle = open(log_file, "w", encoding="utf-8")
        self._log_header()

        # Initialize attributes that will be set during stepping
        self._first_reference_pose_rig: Pose = Pose.identity()
        self.control_input: np.ndarray = np.array([0.0, 0.0])
        self._solve_time_ms: float = 0.0
        self._last_mpc_time_us: int | None = None
        self._last_controller_status: str = "not_run"

    @property
    def current_control_input(self) -> np.ndarray:
        """Return the last controller command [steering_cmd, accel_cmd]."""
        return self.control_input.copy()

    @property
    def last_controller_status(self) -> str:
        """Return the status string from the last controller solve."""
        return self._last_controller_status

    def close(self) -> None:
        """Close the CSV log file handle.

        Callers must close before removing ``log_file`` on Windows, where open
        files cannot be deleted.
        """
        if not self._log_file_handle.closed:
            self._log_file_handle.close()

    def _dynamic_state_to_cg_velocity(
        self, dynamic_state: common_pb2.DynamicState
    ) -> np.ndarray:
        """Convert rig frame velocity to CG frame velocity."""
        return np.array(
            [
                dynamic_state.linear_velocity.x,
                dynamic_state.linear_velocity.y
                + self._vehicle_model.parameters.l_rig_to_cg
                * dynamic_state.angular_velocity.z,
            ]
        )

    def run_controller_and_vehicle_model(
        self, request: controller_pb2.RunControllerAndVehicleModelRequest
    ) -> controller_pb2.RunControllerAndVehicleModelResponse:
        """Run the controller and vehicle model for the given request.

        Args:
            request: Current state, selected trajectory or actuation command,
                and requested future time.

        Returns:
            A response containing the current pose and dynamic state in the local frame.
        """
        logging.debug(
            "run_controller_and_vehicle_model: %s: %s -> %s",
            request.session_uuid,
            request.state.timestamp_us,
            request.future_time_us,
        )

        # Input sanity checks
        if request.state.timestamp_us != self._timestamp_us:
            raise ValueError(
                f"Timestamp mismatch: expected {self._timestamp_us}, "
                f"got {request.state.timestamp_us}"
            )
        command = request.WhichOneof("command")
        if command is None:
            raise ValueError("A trajectory or actuation command is required")
        actuation_mode = command == "actuation_commands"
        if actuation_mode:
            validate_actuation_commands(
                request.actuation_commands,
                request.state.timestamp_us,
                request.future_time_us,
            )
        elif len(request.planned_trajectory_in_rig.poses) == 0:
            raise ValueError("Planned trajectory is empty")
        if request.future_time_us <= request.state.timestamp_us:
            raise ValueError(
                f"future_time_us ({request.future_time_us}) must be greater than "
                f"current timestamp ({request.state.timestamp_us})"
            )
        if request.pose_reporting_interval_us < 0:
            raise ValueError(
                f"pose_reporting_interval_us must be non-negative, got "
                f"{request.pose_reporting_interval_us}"
            )

        # Update the pose (corrected for ground constraints) for the current timestamp
        if request.state.timestamp_us != self._trajectory.timestamps_us[-1]:
            raise ValueError(
                f"Timestamp mismatch: expected {self._trajectory.timestamps_us[-1]}, "
                f"got {request.state.timestamp_us}"
            )
        logging.debug(
            "overriding pose at timestamp %s with %s",
            request.state.timestamp_us,
            request.state.pose,
        )
        corrected_pose = pose_from_grpc(request.state.pose)
        self._trajectory.set_pose(-1, corrected_pose)

        if actuation_mode:
            self._reference_trajectory = None
            self._first_reference_pose_rig = Pose.identity()
        else:
            self._reference_trajectory = trajectory_from_grpc(
                request.planned_trajectory_in_rig
            )
            if self._controller is None:
                self._controller = self._controller_factory()
            if self._actuation_mode:
                self._controller.reset_warm_start()
                self._last_mpc_time_us = None
        self._actuation_mode = actuation_mode

        # Setup and execute the MPC
        # Reinitialize the state
        if request.coerce_dynamic_state:
            velocity_cg = self._dynamic_state_to_cg_velocity(request.state.state)
            self._vehicle_model.coerce_dynamic_state(
                v_cg_x=velocity_cg[0],
                v_cg_y=velocity_cg[1],
                yaw_rate=request.state.state.angular_velocity.z,
                longitudinal_acceleration=request.state.state.linear_acceleration.x,
            )
            if not actuation_mode:
                self._controller.reset_warm_start()
            self.control_input = self._vehicle_model.state[6:8].copy()

        # Determine intermediate reporting timestamps
        if request.pose_reporting_interval_us > 0:
            reporting_timestamps = set(
                range(
                    self._timestamp_us + request.pose_reporting_interval_us,
                    request.future_time_us,
                    request.pose_reporting_interval_us,
                )
            )
        else:
            reporting_timestamps = set()

        # MPC run times
        start_time_us = self._timestamp_us
        if actuation_mode:
            mpc_run_times = set()
            # Sample the interpolated input on the model's 10 ms integration grid,
            # splitting at command knots and reporting boundaries as well.
            command_times = {
                c.timestamp_us
                for c in request.actuation_commands.commands
                if start_time_us < c.timestamp_us < request.future_time_us
            } | set(range(start_time_us + 10_000, request.future_time_us, 10_000))
        else:
            dt_mpc_us = int(1e6 * self._controller.dt_mpc)
            first_mpc_time = (
                self._last_mpc_time_us + dt_mpc_us
                if self._last_mpc_time_us is not None
                else start_time_us
            )
            mpc_run_times = set(
                range(first_mpc_time, request.future_time_us, dt_mpc_us)
            )
            command_times = set()

        # Build sorted list of all timestamps to step to: MPC period
        # boundaries (excluding start, which we're already at), reporting
        # timestamps, and the final future_time_us.
        step_targets = sorted(
            (mpc_run_times - {start_time_us})
            | command_times
            | reporting_timestamps
            | {request.future_time_us}
        )

        # Step through all targets. The controller runs when self._timestamp_us
        # (the time *before* propagation) is at an MPC boundary.
        reported_states: list[
            controller_pb2.RunControllerAndVehicleModelResponse.PropagatedState
        ] = []
        solver_stats = controller_pb2.RunControllerAndVehicleModelResponse.SolverStats()
        if actuation_mode:
            samples = request.actuation_commands.commands
            origin = samples[0].timestamp_us
            times = [c.timestamp_us - origin for c in samples]
            steering = [c.front_steering_angle_rad for c in samples]
            acceleration = [c.acceleration_mps2 for c in samples]
        for target_ts in step_targets:
            pre_step_time = self._timestamp_us
            run_ctrl = pre_step_time in mpc_run_times
            if actuation_mode:
                midpoint = (pre_step_time - origin) + (target_ts - pre_step_time) / 2
                self.control_input = np.array(
                    [
                        np.interp(midpoint, times, steering),
                        np.interp(midpoint, times, acceleration),
                    ]
                )
                self._last_controller_status = "direct_actuation"
                self._solve_time_ms = 0.0
            reported = (
                target_ts in reporting_timestamps or target_ts == request.future_time_us
            )
            self._step(
                target_ts - pre_step_time,
                run_controller=run_ctrl,
                # Actuation mode integrates on a fine grid; log only reported states.
                log=reported or not actuation_mode,
            )
            if run_ctrl:
                solver_stats.solve_count += 1
                solver_stats.failed_solve_count += (
                    self._last_controller_status.startswith("failed:")
                )

            # Record state at reporting timestamps and at the final timestamp
            if reported:
                pose_grpc = pose_to_grpc(self._trajectory.last_pose)
                dyn_state = self._build_dynamic_state_in_rig_frame()
                reported_states.append(
                    controller_pb2.RunControllerAndVehicleModelResponse.PropagatedState(
                        timestamp_us=self._timestamp_us,
                        pose_local_to_rig=pose_grpc,
                        pose_local_to_rig_estimated=pose_grpc,
                        dynamic_state=dyn_state,
                        dynamic_state_estimated=dyn_state,
                    )
                )

        return controller_pb2.RunControllerAndVehicleModelResponse(
            states=reported_states,
            solver_stats=solver_stats,
        )

    def _build_dynamic_state_in_rig_frame(self) -> common_pb2.DynamicState:
        """Builds the DynamicState message with velocities and accelerations
        converted from CG frame to rig frame.

        The rig frame is offset from the CG by l_rig_to_cg along the x-axis.
        The transformation accounts for:
        - Velocity: v_rig = v_cg + omega × r_cg_to_rig
        - Acceleration: a_rig = a_cg + alpha × r_cg_to_rig + omega × (omega × r_cg_to_rig)

        Where r_cg_to_rig = [-l_rig_to_cg, 0, 0] (CG is ahead of rig origin).
        """
        l_rig_to_cg = self._vehicle_model.parameters.l_rig_to_cg
        state = self._vehicle_model.state
        accels = self._vehicle_model.accelerations

        # Extract CG-frame quantities
        v_cg_x = state[3]  # Longitudinal velocity at CG
        v_cg_y = state[4]  # Lateral velocity at CG
        yaw_rate = state[5]  # Angular velocity (yaw rate)

        a_cg_x = accels[0]  # Longitudinal acceleration at CG (= state[7])
        a_cg_y = accels[1]  # Lateral acceleration at CG
        d_yaw_rate = accels[2]  # Angular acceleration

        # Convert velocity from CG to rig frame:
        # v_rig = v_cg + omega × r_cg_to_rig
        # omega × [-l, 0, 0] = [0, 0, yaw_rate] × [-l, 0, 0] = [0, -yaw_rate * l, 0]
        v_rig_x = v_cg_x
        v_rig_y = v_cg_y - yaw_rate * l_rig_to_cg

        # Convert acceleration from CG to rig frame:
        # a_rig = a_cg + alpha × r_cg_to_rig + omega × (omega × r_cg_to_rig)
        # alpha × [-l, 0, 0] = [0, 0, d_yaw] × [-l, 0, 0] = [0, -d_yaw * l, 0]
        # omega × (omega × r) = omega × [0, -yaw_rate * l, 0]
        #                     = [0, 0, yaw_rate] × [0, -yaw_rate * l, 0]
        #                     = [yaw_rate² * l, 0, 0]
        a_rig_x = a_cg_x + yaw_rate * yaw_rate * l_rig_to_cg
        a_rig_y = a_cg_y - d_yaw_rate * l_rig_to_cg

        return common_pb2.DynamicState(
            linear_velocity=common_pb2.Vec3(x=v_rig_x, y=v_rig_y, z=0.0),
            angular_velocity=common_pb2.Vec3(x=0.0, y=0.0, z=yaw_rate),
            linear_acceleration=common_pb2.Vec3(x=a_rig_x, y=a_rig_y, z=0.0),
            angular_acceleration=common_pb2.Vec3(x=0.0, y=0.0, z=d_yaw_rate),
        )

    def _step(self, dt_us: int, run_controller: bool = True, log: bool = True) -> None:
        """Execute one simulation step.

        Args:
            dt_us: Time step in microseconds.
            run_controller: If True, run the MPC controller to update
                control_input before propagating. If False, propagate using the
                existing control_input
            log: If True, append the resulting state to the controller log.
        """
        # Reset the integrated positional states (x, y, psi)
        # This is equivalent to resetting the vehicle model to the origin so we can
        # compute the relative pose over the propagation time
        self._vehicle_model.reset_origin()

        if run_controller:
            # Transform reference trajectory to rig frame
            ref_in_rig = self._get_reference_in_rig_frame()
            if ref_in_rig is None:
                raise ValueError(
                    "Cannot step controller: no reference trajectory set. "
                )

            # Build controller input
            ctrl_input = ControllerInput(
                state=self._vehicle_model.state.copy(),
                reference_trajectory=ref_in_rig,
                timestamp_us=self._timestamp_us,
            )

            # Compute control
            ctrl_output = self._controller.compute_control(ctrl_input)
            if ctrl_output.control is not None:
                self.control_input = ctrl_output.control
            self._last_controller_status = ctrl_output.status
            self._last_mpc_time_us = self._timestamp_us

            # Cache info for logging
            self._solve_time_ms = ctrl_output.solve_time_ms
            if ref_in_rig is not None and len(ref_in_rig) > 0:
                self._first_reference_pose_rig = ref_in_rig.get_pose(0)

        # Advance the vehicle model and update the trajectory history
        pose_rig_t0_to_rig_t1 = self._vehicle_model.advance(
            self.control_input, dt_us * 1e-6
        )
        self._timestamp_us += dt_us

        # Update trajectory
        logging.debug(
            "pose_rig_t0_to_rig_t1: %s, %s",
            pose_rig_t0_to_rig_t1.vec3,
            pose_rig_t0_to_rig_t1.quat,
        )
        self._trajectory.update_relative(self._timestamp_us, pose_rig_t0_to_rig_t1)
        logging.debug(
            "current pose local to rig: %s, %s",
            self._trajectory.last_pose.vec3,
            self._trajectory.last_pose.quat,
        )

        if log:
            self._log()

    def _get_reference_in_rig_frame(self) -> Trajectory | None:
        """Transform reference trajectory to current rig frame.

        Returns:
            Reference trajectory transformed to rig frame, or None if no reference.
        """
        if self._reference_trajectory is None:
            return None

        pose_local_to_rig_at_ref_start = self._trajectory.interpolate_pose(
            self._reference_trajectory.timestamps_us[0]
        )
        return self._reference_trajectory.transform(
            self._trajectory.last_pose.inverse() @ pose_local_to_rig_at_ref_start
        )

    def _log_header(self) -> None:
        """Write CSV header."""
        self._log_file_handle.write("timestamp_us,")
        self._log_file_handle.write("x,y,z,")
        self._log_file_handle.write("qx,qy,qz,qw,")
        self._log_file_handle.write("vx,vy,wz,")
        self._log_file_handle.write("u_steering_angle,")
        self._log_file_handle.write("u_longitudinal_actuation,")
        self._log_file_handle.write("ref_traj_0_x,ref_traj_0_y,")
        self._log_file_handle.write("front_steering_angle,")
        self._log_file_handle.write("acceleration,")
        self._log_file_handle.write("x_ref_0,y_ref_0,")
        self._log_file_handle.write("yaw_ref_0\n")

    def _log(self) -> None:
        """Write CSV row."""
        self._log_file_handle.write(f"{self._timestamp_us},")
        for i in range(3):
            self._log_file_handle.write(f"{self._trajectory.last_pose.vec3[i]},")
        for i in range(4):
            self._log_file_handle.write(f"{self._trajectory.last_pose.quat[i]},")
        for i in range(3):
            self._log_file_handle.write(f"{self._vehicle_model.state[i + 3]},")
        for i in range(2):
            self._log_file_handle.write(f"{self.control_input[i]},")
        if self._reference_trajectory is not None:
            first_pos = self._reference_trajectory.positions[0]
            for i in range(2):
                self._log_file_handle.write(f"{first_pos[i]},")
        else:
            self._log_file_handle.write("0.0,0.0,")
        self._log_file_handle.write(f"{self._vehicle_model.front_steering_angle},")
        self._log_file_handle.write(f"{self._vehicle_model.state[7]},")
        for i in range(2):
            self._log_file_handle.write(f"{self._first_reference_pose_rig.vec3[i]},")
        self._log_file_handle.write(f"{self._first_reference_pose_rig.yaw()}\n")


def create_system(
    log_file: str,
    initial_state: common_pb2.StateAtTime,
    controller_config: ControllerConfig,
    vehicle_parameters: SingleTrackBicycleModelParameters | None = None,
) -> System:
    """Create a System with the specified controller configuration.

    The configured vehicle model is ready immediately. The MPC is created lazily
    when the first trajectory command arrives.

    Args:
        log_file: Path to CSV log file
        initial_state: Initial vehicle state from gRPC
        controller_config: Full controller configuration.
        vehicle_parameters: Session override for the configured default vehicle.

    Returns:
        System instance with the specified controller

    Example:
        system = create_system("log.csv", initial_state, ControllerConfig())
    """
    if vehicle_parameters is None:
        vehicle_parameters = controller_config.default_vehicle

    def create_controller() -> MPCController:
        return mpc_controllers.create(
            controller_config.mpc_implementation,
            vehicle_params=vehicle_parameters,
            gains=controller_config.gains,
            n_horizon=controller_config.n_horizon,
            dt_mpc=controller_config.dt_mpc,
        )

    return System(
        log_file=log_file,
        initial_state_grpc=initial_state,
        controller_factory=create_controller,
        vehicle_parameters=vehicle_parameters,
    )
