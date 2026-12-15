# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Policy event for event-based simulation loop.

Opens the per-step StepContext, gathers observations (egopose, route,
navigation instruction, recording ground truth), queries the driver, and writes
the selected trajectory or actuator command into the downstream context.
"""

from __future__ import annotations

import logging
import time

import numpy as np
from alpasim_grpc.v0.common_pb2 import ActuationCommands
from alpasim_runtime.events.base import (
    EndSimulationException,
    EventPriority,
    EventQueue,
    RecurringEvent,
)
from alpasim_runtime.events.force_gt_utils import controller_reference_trajectory
from alpasim_runtime.events.state import RolloutState, ServiceBundle
from alpasim_runtime.nav_route import NO_INSTRUCTION, Navigator
from alpasim_runtime.route_generator import RouteGenerator
from alpasim_runtime.telemetry.telemetry_context import try_get_context
from alpasim_runtime.vectorized_observation import build_vectorized_observation
from alpasim_utils import geometry

logger = logging.getLogger(__name__)


class PolicyEvent(RecurringEvent):
    """Open per-step context, gather observations, query driver.

    Handles egopose submission, sync tracking, route updates, navigation
    instructions, and recording ground-truth submission.  Everything after the
    driver query (controller,
    physics, traffic, commit) is handled by downstream pipeline events.
    """

    priority: int = EventPriority.POLICY

    def __init__(
        self,
        timestamp_us: int,
        policy_timestep_us: int,
        services: ServiceBundle,
        camera_ids: list[str],
        route_generator: RouteGenerator | None,
        send_recording_ground_truth: bool,
        send_vectorized_observation: bool,
        navigation: Navigator | None = None,
    ):
        super().__init__(timestamp_us=timestamp_us)
        self.interval_us = policy_timestep_us
        self.services = services
        self.camera_ids = camera_ids
        self.route_generator = route_generator
        # Source of the turn-by-turn text sent with the observations; None runs
        # the driver without navigation.
        self.navigation = navigation
        self.send_recording_ground_truth = send_recording_ground_truth
        self.send_vectorized_observation = send_vectorized_observation

    async def run(self, state: RolloutState, queue: EventQueue) -> None:
        step_start_us = self.timestamp_us
        target_time_us = step_start_us + self.interval_us
        svc = self.services

        # --- Step boundary: fill timing on existing StepContext ---
        assert (
            state.step_context is not None
        ), "StepContext must exist before PolicyEvent (created by StepEvent)"
        state.step_context.step_start_us = step_start_us
        state.step_context.target_time_us = target_time_us
        state.step_context.force_gt = target_time_us in state.unbound.force_gt_period

        # --- Sensor sync validation ---
        if state.unbound.assert_zero_decision_delay:
            assert_sensors_up_to_date(state, step_start_us, self.camera_ids)

        # --- Submit observations concurrently ---
        # Send all egomotion observations since the last update, not just the
        # latest one.  When pose_reporting_interval_us > 0 the controller
        # produces intermediate poses that StepEvent appends to the estimated
        # trajectory.  The driver should receive every one of them.
        all_ts = state.ego_trajectory_estimate.timestamps_us
        if state.last_egopose_update_us is None:
            mask = all_ts <= step_start_us
        else:
            mask = (all_ts > state.last_egopose_update_us) & (all_ts <= step_start_us)
        ts_arr = all_ts[mask]
        if len(ts_arr) == 0:
            ts_arr = np.array([step_start_us], dtype=np.uint64)

        ego_trajectory = state.ego_trajectory_estimate.trajectory().interpolate(ts_arr)
        dynamics_arr = state.ego_trajectory_estimate.interpolate_dynamics(ts_arr)
        dynamic_states_in_rig = geometry.array_to_dynamic_states(dynamics_arr)

        # Route, navigation and ground truth all locate the ego at step_start_us,
        # so the poses they use have to be the ones for this step.  The route
        # needs both trajectories: the true one to place the ego on the map, the
        # estimate for the frame it is sent in.
        if (
            self.route_generator is not None
            or self.navigation is not None
            or self.send_recording_ground_truth
        ):
            latest_us = int(state.ego_trajectory.timestamps_us[-1])
            if latest_us != step_start_us:
                raise ValueError(
                    f"Timestamp mismatch: ego_trajectory at {latest_us} "
                    f"!= {step_start_us}"
                )
        if self.route_generator is not None:
            latest_us = int(state.ego_trajectory_estimate.timestamps_us[-1])
            if latest_us != step_start_us:
                raise ValueError(
                    f"Timestamp mismatch: ego_trajectory_estimate at {latest_us} "
                    f"!= {step_start_us}"
                )

        ctx = state.step_context
        ctx.track_task(
            svc.driver.submit_trajectory(ego_trajectory, dynamic_states_in_rig)
        )
        if self.send_vectorized_observation:
            pose_local_to_physical_ego = state.ego_trajectory.interpolate(
                np.array([step_start_us], dtype=np.uint64)
            ).last_pose
            ctx.track_task(
                svc.driver.submit_vectorized_observation(
                    build_vectorized_observation(
                        timestamp_us=step_start_us,
                        vector_map=state.unbound.vector_map,
                        traffic_objects=state.traffic_objs,
                        pose_local_to_physical_ego=pose_local_to_physical_ego,
                    )
                )
            )

        route_in_rig: np.ndarray | None = None
        if self.route_generator is not None:
            # Generating the route projects the ego onto the map, which only the
            # true pose locates correctly.  The waypoints then travel to the
            # driver in the rig frame the driver reconstructs from the egomotion
            # estimate it was sent, so hand them over in that frame rather than
            # the true one, which would offset them by the egomotion error.
            pose_local_to_rig = state.ego_trajectory.last_pose
            pose_local_to_rig_estimated = state.ego_trajectory_estimate.last_pose
            route = self.route_generator.generate_route(
                step_start_us, pose_local_to_rig
            )
            route = route.transform(pose_local_to_rig).transform(
                pose_local_to_rig_estimated.inverse()
            )
            route = RouteGenerator.prepare_for_policy(route)
            route_in_rig = route.waypoints
            ctx.track_task(svc.driver.submit_route(step_start_us, route))

        if self.navigation is not None:
            # Recorded navigation locates the ego along the recorded route from
            # the true pose; geometry navigation reads the route just generated.
            instruction = self.navigation.lookup(
                state.ego_trajectory.last_pose.vec3, route_in_rig
            )
            # The driver keeps the last instruction it received, so a step without one
            # sends the empty instruction rather than leaving a stale one in place.
            ctx.track_task(
                svc.driver.submit_navigation(
                    step_start_us,
                    instruction if instruction is not None else NO_INSTRUCTION,
                )
            )

        if self.send_recording_ground_truth:
            gt_traj = state.unbound.gt_ego_trajectory
            pose_local_to_rig = state.ego_trajectory.last_pose
            traj_in_rig = gt_traj.transform(pose_local_to_rig.inverse())
            ctx.track_task(
                svc.driver.submit_recording_ground_truth(step_start_us, traj_in_rig)
            )

        # Barrier: all observations (images + egopose + route + navigation + GT)
        # must reach the driver before we call drive().
        barrier_start = time.perf_counter()
        await ctx.drain_outstanding_tasks()
        telemetry_ctx = try_get_context()
        if telemetry_ctx is not None:
            telemetry_ctx.record_observation_barrier(
                time.perf_counter() - barrier_start
            )
        state.last_egopose_update_us = step_start_us

        if ctx.force_gt and state.unbound.skip_driver_during_force_gt:
            state.data_sensorsim_to_driver = None
            state.step_context.driver_command = controller_reference_trajectory(
                state.force_gt_trajectory,
                step_start_us,
                state.unbound.control_timestep_us,
            )
            return

        # --- Driver query ---
        command, terminate_session = await svc.driver.drive(
            time_now_us=step_start_us,
            time_query_us=target_time_us,
            renderer_data=state.data_sensorsim_to_driver,
        )
        state.data_sensorsim_to_driver = None  # Consumed

        if terminate_session:
            logger.info(
                "Driver requested session termination at sim_time=%d us", step_start_us
            )
            raise EndSimulationException()

        # --- Transform from noisy to true local frame ---
        state.step_context.driver_command = (
            command
            if isinstance(command, ActuationCommands)
            else transform_trajectory_from_noisy_to_true_local_frame(state, command)
        )


def assert_sensors_up_to_date(
    state: RolloutState, step_start_us: int, camera_ids: list[str]
) -> None:
    """Validate that egopose and all camera frames are current before the policy decision."""
    # --- egopose freshness ---
    latest_ego_us = int(state.ego_trajectory_estimate.timestamps_us[-1])
    if latest_ego_us != step_start_us:
        raise ValueError(
            f"Egopose not up to date at {step_start_us}: "
            f"ego_trajectory_estimate latest timestamp is {latest_ego_us}"
        )

    # --- camera freshness ---
    stale = []
    for cid in camera_ids:
        frame_us = state.last_camera_frame_us.get(cid)
        if frame_us is None or frame_us > step_start_us:
            stale.append(cid)
    if stale:
        raise ValueError(f"Cameras not up to date at {step_start_us}: {stale}")


def transform_trajectory_from_noisy_to_true_local_frame(
    state: RolloutState, drive_trajectory_noisy: geometry.Trajectory
) -> geometry.Trajectory:
    """Transform trajectory from noisy local frame to true local frame.

    The driver operates in the "noisy" (estimated) rig frame. To map its output
    into the true local frame we:

    1. Undo the estimated rig frame:  ``T_estimate_inv * traj``
    2. Apply the true rig frame:      ``T_true * result``

    When no egomotion noise model is active, ``ego_trajectory_estimate`` tracks
    ``ego_trajectory`` exactly and the transform is identity.  When noise is
    present the two trajectories diverge and this mapping compensates for the
    drift the driver doesn't know about.
    """
    return drive_trajectory_noisy.transform(
        state.ego_trajectory_estimate.last_pose.inverse()
    ).transform(state.ego_trajectory.last_pose)
