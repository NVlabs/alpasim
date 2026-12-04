# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Tests for StepEvent lifecycle management."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from alpasim_grpc.v0.logging_pb2 import LogEntry, RolloutMetadata
from alpasim_runtime.broadcaster import MessageBroadcaster
from alpasim_runtime.events.base import EventQueue
from alpasim_runtime.events.state import RolloutState, ServiceBundle, StepContext
from alpasim_runtime.events.step import InitialStepEvent, StepEvent, log_actor_poses
from alpasim_utils.geometry import (
    DynamicTrajectory,
    Pose,
    Trajectory,
    pose_to_grpc,
    trajectory_to_grpc,
)

from eval.runtime_evaluator import RuntimeEvaluator
from eval.schema import EvalConfig, MetricVehicleConfig


def _make_pose(x: float, y: float, z: float) -> Pose:
    return Pose(
        np.array([x, y, z], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )


def _make_trajectory(start_us: int, stop_us: int, step_us: int) -> Trajectory:
    timestamps = list(range(start_us, stop_us + 1, step_us))
    poses = [_make_pose(float(t) / 1e6, 0.0, 0.0) for t in timestamps]
    return Trajectory.from_poses(
        timestamps=np.array(timestamps, dtype=np.uint64),
        poses=poses,
    )


class TestStepEventInitialCase:
    """StepEvent at scene_start_us with no prior StepContext (bootstrap)."""

    @pytest.mark.asyncio
    async def test_creates_step_context_when_none(
        self,
        rollout_state: RolloutState,
        service_bundle: ServiceBundle,
    ) -> None:
        rollout_state.step_context = None
        event = StepEvent(
            timestamp_us=0,
            control_timestep_us=100_000,
            services=service_bundle,
        )
        queue = EventQueue()

        await event.run(rollout_state, queue)

        assert rollout_state.step_context is not None
        assert rollout_state.step_context.outstanding_tasks == []

    @pytest.mark.asyncio
    async def test_logs_initial_actor_poses(
        self,
        rollout_state: RolloutState,
        service_bundle: ServiceBundle,
        mock_broadcaster: AsyncMock,
    ) -> None:
        rollout_state.step_context = None
        event = StepEvent(
            timestamp_us=0,
            control_timestep_us=100_000,
            services=service_bundle,
        )
        queue = EventQueue()

        await event.run(rollout_state, queue)

        mock_broadcaster.broadcast.assert_called()

    @pytest.mark.asyncio
    async def test_seeds_step_wall_start(
        self,
        rollout_state: RolloutState,
        service_bundle: ServiceBundle,
    ) -> None:
        rollout_state.step_context = None
        rollout_state.step_wall_start = 0.0
        event = StepEvent(
            timestamp_us=0,
            control_timestep_us=100_000,
            services=service_bundle,
        )
        queue = EventQueue()

        await event.run(rollout_state, queue)

        assert rollout_state.step_wall_start > 0.0


class TestStepEventNormalCase:
    """StepEvent during steady-state simulation with a filled StepContext."""

    @pytest.mark.asyncio
    async def test_replaces_step_context_with_fresh_one(
        self,
        rollout_state: RolloutState,
        service_bundle: ServiceBundle,
    ) -> None:
        """After committing, step_context is a fresh StepContext (not None)."""
        # State ego_trajectory ends at 200_000; corrected must start after that.
        ego_traj = _make_trajectory(300_000, 300_000, 100_000)
        zero_dynamics = np.zeros((len(ego_traj), 12), dtype=np.float64)
        dynamic_traj = DynamicTrajectory.from_trajectory_and_dynamics(
            ego_traj, zero_dynamics
        )

        old_ctx = StepContext(step_start_us=200_000, target_time_us=300_000)
        old_ctx.ego_true = dynamic_traj
        old_ctx.ego_estimated = dynamic_traj
        old_ctx.corrected_ego_trajectory = ego_traj
        rollout_state.step_context = old_ctx

        event = StepEvent(
            timestamp_us=200_000,
            control_timestep_us=100_000,
            services=service_bundle,
        )
        queue = EventQueue()
        await event.run(rollout_state, queue)

        assert rollout_state.step_context is not old_ctx
        assert rollout_state.step_context is not None
        assert rollout_state.step_context.outstanding_tasks == []
        assert rollout_state.step_context.step_start_us == 0  # fresh defaults


@pytest.mark.asyncio
@pytest.mark.parametrize("first_policy_us", [0, 200_000])
@pytest.mark.parametrize("initial_event", [InitialStepEvent, StepEvent])
async def test_initial_actor_log_builds_eval_trajectory(
    rollout_state: RolloutState,
    service_bundle: ServiceBundle,
    tmp_path: Path,
    first_policy_us: int,
    initial_event: type[InitialStepEvent] | type[StepEvent],
) -> None:
    unbound = rollout_state.unbound
    unbound.first_policy_timestamp_us = first_policy_us
    rollout_state.step_context = None
    rollout_state.ego_trajectory = DynamicTrajectory.from_trajectory_and_dynamics(
        unbound.gt_ego_trajectory,
        np.zeros((len(unbound.gt_ego_trajectory), 12), dtype=np.float64),
    )
    (tmp_path / "run_metadata.yaml").write_text(
        "run_uuid: test-run\nrun_name: initial-state\n"
    )
    evaluator = RuntimeEvaluator(
        EvalConfig(
            vehicle=MetricVehicleConfig(
                vehicle_shrink_factor=0.0, vehicle_corner_roundness=0.0
            )
        ),
        unbound.rollout_uuid,
        str(tmp_path / "rollouts" / "test-scene"),
        vector_map=None,
    )
    broadcaster = MessageBroadcaster(handlers=[evaluator])
    service_bundle.broadcaster = broadcaster
    await broadcaster.broadcast(
        LogEntry(
            rollout_metadata=RolloutMetadata(
                session_metadata=RolloutMetadata.SessionMetadata(
                    session_uuid=unbound.rollout_uuid,
                    start_timestamp_us=unbound.egomotion_context_start_us,
                    control_timestep_us=unbound.control_timestep_us,
                ),
                actor_definitions=RolloutMetadata.ActorDefinitions(
                    actor_aabb=[
                        RolloutMetadata.ActorDefinitions.ActorAABB(
                            actor_id="EGO", aabb=unbound.ego_aabb.to_grpc()
                        )
                    ]
                ),
                transform_ego_coords_rig_to_aabb=pose_to_grpc(
                    unbound.transform_ego_coords_ds_to_aabb
                ),
                ego_rig_recorded_ground_truth_trajectory=trajectory_to_grpc(
                    unbound.gt_ego_trajectory
                ),
            )
        )
    )
    if initial_event is InitialStepEvent:
        event = InitialStepEvent(timestamp_us=0, services=service_bundle)
        await event.handle(rollout_state, EventQueue())
    else:
        event = StepEvent(
            timestamp_us=0, control_timestep_us=100_000, services=service_bundle
        )
        await event.run(rollout_state, EventQueue())
    await log_actor_poses(
        rollout_state, np.array([300_000], dtype=np.uint64), broadcaster
    )

    result = evaluator.build_eval_input()

    assert result is not None
    trajectory, _ = result.actor_trajectories["EGO"]
    expected = [0, 300_000] if first_policy_us == 0 else [0, 200_000, 300_000]
    np.testing.assert_array_equal(trajectory.timestamps_us, expected)
    np.testing.assert_allclose(trajectory.positions[:, 0], np.array(expected) / 1e6)
