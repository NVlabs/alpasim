# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from alpasim_runtime.config import PhysicsUpdateMode
from alpasim_runtime.errors import InvalidSceneError
from alpasim_runtime.event_loop import (
    EventBasedRollout,
    _build_initial_ego_trajectory,
    _build_traffic_session_trajectory,
    create_event_rollout,
)
from alpasim_runtime.events.base import Event, SimulationEndEvent
from alpasim_runtime.events.policy import PolicyEvent
from alpasim_runtime.events.step import InitialStepEvent
from alpasim_utils.geometry import DynamicTrajectory, Pose, Trajectory
from alpasim_utils.logs import LogWriter
from alpasim_utils.scenario import TrafficObjects
from alpasim_utils.types import T0_AUTO, ClipDataSource, Scene


def test_three_arm_fork_initialization_preserves_parent_and_known_shift() -> None:
    timestamps_us = np.array([0, 100_000, 200_000], dtype=np.uint64)
    parent_history = Trajectory.from_poses(
        timestamps_us,
        [
            Pose(
                np.array([x, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            )
            for x in [0.0, 1.0, 2.0]
        ],
    )
    shifted_history = parent_history.transform(
        Pose(
            np.array([5.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        ),
        is_relative=True,
    )
    recording_gt = parent_history

    def _unbound(fork_history: Trajectory | None) -> SimpleNamespace:
        return SimpleNamespace(
            fork_ego_history=fork_history,
            gt_ego_trajectory=recording_gt,
            egomotion_context_start_us=0,
            first_policy_timestamp_us=200_000,
            end_timestamp_us=200_000,
            transform_ego_coords_ds_to_aabb=Pose.identity(),
        )

    parent_unbound = _unbound(None)
    matching_unbound = _unbound(parent_history)
    shifted_unbound = _unbound(shifted_history)

    parent_seed = _build_initial_ego_trajectory(parent_unbound)
    matching_seed = _build_initial_ego_trajectory(matching_unbound)
    shifted_seed = _build_initial_ego_trajectory(shifted_unbound)

    np.testing.assert_allclose(matching_seed.positions, parent_seed.positions)
    np.testing.assert_allclose(
        shifted_seed.positions,
        parent_seed.positions + np.array([5.0, 0.0, 0.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        shifted_seed.dynamics[:, :3], matching_seed.dynamics[:, :3]
    )

    matching_traffic_ego = _build_traffic_session_trajectory(matching_unbound)
    shifted_traffic_ego = _build_traffic_session_trajectory(shifted_unbound)
    np.testing.assert_allclose(matching_traffic_ego.positions, parent_seed.positions)
    np.testing.assert_allclose(
        shifted_traffic_ego.positions,
        parent_seed.positions + np.array([5.0, 0.0, 0.0], dtype=np.float32),
    )


def test_fork_initialization_keeps_history_before_render_warmup() -> None:
    timestamps_us = np.array([0, 100_000, 200_000], dtype=np.uint64)
    history = Trajectory.from_poses(
        timestamps_us,
        [
            Pose(
                np.array([x, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            )
            for x in [0.0, 1.0, 2.0]
        ],
    )
    common = {
        "gt_ego_trajectory": history,
        "egomotion_context_start_us": 100_000,
        "first_policy_timestamp_us": 200_000,
    }

    fork_seed = _build_initial_ego_trajectory(
        SimpleNamespace(fork_ego_history=history, **common)
    )
    recording_seed = _build_initial_ego_trajectory(
        SimpleNamespace(fork_ego_history=None, **common)
    )

    assert fork_seed.timestamps_us.tolist() == [0, 100_000, 200_000]
    assert recording_seed.timestamps_us.tolist() == [100_000, 200_000]


def test_fork_traffic_ego_starts_at_egomotion_context_start() -> None:
    """CATK crops its map around the first traffic ego poses; a long parent
    history must not move that crop away from the handoff."""
    timestamps_us = np.arange(0, 10_000_001, 100_000, dtype=np.uint64)
    history = Trajectory.from_poses(
        timestamps_us,
        [
            Pose(
                np.array([float(i), 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            )
            for i in range(len(timestamps_us))
        ],
    )

    traffic_ego = _build_traffic_session_trajectory(
        SimpleNamespace(
            fork_ego_history=history,
            gt_ego_trajectory=history,
            egomotion_context_start_us=9_000_000,
            end_timestamp_us=12_000_000,
            transform_ego_coords_ds_to_aabb=Pose.identity(),
        )
    )

    assert traffic_ego.time_range_us.start == 9_000_000
    assert traffic_ego.time_range_us.stop == 10_000_001
    np.testing.assert_allclose(traffic_ego.positions[0], [90.0, 0.0, 0.0])


def test_initial_event_schedule_uses_policy_and_end_timestamps() -> None:
    rollout = cast(Any, object.__new__(EventBasedRollout))
    rollout.unbound = SimpleNamespace(
        route_navigator=None,
        geometry_navigation=False,
        egomotion_context_start_us=100,
        render_start_timestamp_us=150,
        first_policy_timestamp_us=150,
        closed_loop_start_us=200,
        end_timestamp_us=300,
        control_timestep_us=100,
        send_recording_ground_truth=False,
        send_vectorized_observation=False,
    )
    rollout.runtime_cameras = []
    rollout.driver = MagicMock()
    rollout.controller = MagicMock()
    rollout.physics = MagicMock()
    rollout.trafficsim = MagicMock()
    rollout.frame_quality = MagicMock()
    rollout.broadcaster = MagicMock()
    rollout.planner_delay_buffer = MagicMock()
    rollout.route_generator = None
    rollout.renderer_service = MagicMock()

    class _FakeRenderEvent(Event):
        priority = 10

        async def handle(self, *_args, **_kwargs) -> None:  # pragma: no cover
            return

    def _fake_render_event(**kwargs) -> Event:
        return _FakeRenderEvent(timestamp_us=kwargs["scene_start_us"])

    rollout.renderer_service.make_initial_render_event.side_effect = _fake_render_event

    queue = rollout._create_initial_events()
    events = list(queue.queue)

    policy = next(e for e in events if isinstance(e, PolicyEvent))
    end = next(e for e in events if isinstance(e, SimulationEndEvent))
    render = next(e for e in events if isinstance(e, _FakeRenderEvent))
    same_timestamp_events = sorted(e for e in events if e.timestamp_us == 100)

    # ``scene_start_us`` is anchored to the rollout start so the renderer's
    # scheduling/prefetch covers any prerun before the first GT camera frame.
    assert render.timestamp_us == 100
    assert isinstance(same_timestamp_events[0], InitialStepEvent)
    assert isinstance(same_timestamp_events[1], _FakeRenderEvent)
    assert policy.timestamp_us == 150
    assert end.timestamp_us == 300
    assert (
        rollout.renderer_service.make_initial_render_event.call_args.kwargs[
            "frame_quality"
        ]
        is rollout.frame_quality
    )


def test_create_event_rollout_uses_renderer_service() -> None:
    captured_kwargs: dict[str, object] = {}

    def fake_event_based_rollout(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(**kwargs)

    from unittest.mock import patch

    renderer_service = MagicMock()
    with patch(
        "alpasim_runtime.event_loop.EventBasedRollout", fake_event_based_rollout
    ):
        rollout = create_event_rollout(
            unbound=MagicMock(),
            data_source=MagicMock(),
            driver=MagicMock(),
            renderer_service=renderer_service,
            physics=MagicMock(),
            trafficsim=MagicMock(),
            controller=MagicMock(),
            frame_quality=MagicMock(),
            camera_catalog=MagicMock(),
            eval_config=MagicMock(),
            eval_executor=MagicMock(),
        )

    assert captured_kwargs["renderer_service"] is renderer_service
    assert rollout.renderer_service is renderer_service


def _build_map_less_rollout(
    simple_trajectory: Trajectory,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    eval_config: SimpleNamespace,
    frame_quality: MagicMock,
) -> EventBasedRollout:
    monkeypatch.setattr("alpasim_runtime.event_loop.RuntimeEvaluator", MagicMock())
    monkeypatch.setattr(
        "alpasim_runtime.event_loop.RouteGenerator.create",
        MagicMock(return_value=None),
    )

    unbound = SimpleNamespace(
        egomotion_context_start_us=0,
        first_policy_timestamp_us=100_000,
        closed_loop_start_us=300_000,
        gt_ego_trajectory=simple_trajectory,
        fork_ego_history=None,
        traffic_objs=TrafficObjects(),
        planner_delay_us=0,
        vector_map=None,
        route_generator_type="RECORDED",
        route_start_offset_m=0.0,
        route_navigator=None,
        geometry_navigation=False,
        rollout_uuid="rollout",
        scene=Scene(ClipDataSource("scene", "test-uuid"), T0_AUTO),
        save_path_root=str(tmp_path),
        write_asl=False,
    )

    return EventBasedRollout(
        unbound=unbound,
        data_source=MagicMock(),
        driver=MagicMock(),
        renderer_service=MagicMock(),
        physics=MagicMock(),
        trafficsim=MagicMock(),
        controller=MagicMock(),
        frame_quality=frame_quality,
        camera_catalog=MagicMock(),
        eval_config=eval_config,
        eval_executor=MagicMock(),
    )


def test_initial_ego_context_uses_all_gt_samples_through_first_policy(
    simple_trajectory: Trajectory,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame_quality = MagicMock(skip=False)
    rollout = _build_map_less_rollout(
        simple_trajectory,
        tmp_path,
        monkeypatch,
        eval_config=SimpleNamespace(
            enabled=True, scene_score=SimpleNamespace(enabled=False)
        ),
        frame_quality=frame_quality,
    )

    assert rollout.ego_trajectory_estimate.timestamps_us.tolist() == [0, 100_000]
    assert not any(
        isinstance(handler, LogWriter) for handler in rollout.broadcaster.handlers
    )
    assert frame_quality not in rollout.broadcaster.handlers
    state = rollout._create_rollout_state()
    assert state.last_egopose_update_us is None


@pytest.mark.parametrize("online_maps", ["off", "no sidecar for the scene"])
def test_map_less_rollout_with_scene_score_is_an_invalid_scene(
    simple_trajectory: Trajectory,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    online_maps: str,
) -> None:
    directory = None
    if online_maps == "no sidecar for the scene":
        directory = tmp_path / "online-maps"
        directory.mkdir()
        (directory / "other-uuid.online_map.json.gz").touch()
    with pytest.raises(InvalidSceneError, match="eval.scene_score.enabled=false"):
        _build_map_less_rollout(
            simple_trajectory,
            tmp_path,
            monkeypatch,
            eval_config=SimpleNamespace(
                enabled=True,
                scene_score=SimpleNamespace(enabled=True),
                online_map=SimpleNamespace(directory=directory and str(directory)),
            ),
            frame_quality=MagicMock(skip=False),
        )


def test_scene_without_static_map_runs_on_its_online_map(
    simple_trajectory: Trajectory,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The eval service scores `offroad` on the scene's online-map sidecar.
    directory = tmp_path / "online-maps"
    directory.mkdir()
    (directory / "test-uuid.online_map.json.gz").touch()
    _build_map_less_rollout(
        simple_trajectory,
        tmp_path,
        monkeypatch,
        eval_config=SimpleNamespace(
            enabled=True,
            scene_score=SimpleNamespace(enabled=True),
            online_map=SimpleNamespace(directory=str(directory)),
        ),
        frame_quality=MagicMock(skip=False),
    )


@pytest.mark.asyncio
async def test_runtime_work_drains_step_tasks_before_quality() -> None:
    order: list[str] = []
    rollout = cast(Any, object.__new__(EventBasedRollout))
    rollout._frame_quality_enabled = True
    rollout.frame_quality = SimpleNamespace(
        drain=AsyncMock(side_effect=lambda: order.append("quality"))
    )
    state = SimpleNamespace(
        step_context=SimpleNamespace(
            drain_outstanding_tasks=AsyncMock(side_effect=lambda: order.append("step"))
        )
    )

    await rollout._drain_runtime_work(state)

    assert order == ["step", "quality"]


@pytest.mark.asyncio
async def test_force_gt_physics_blend_extends_through_controller_lookahead(
    simple_trajectory: Trajectory,
) -> None:
    rollout = cast(Any, object.__new__(EventBasedRollout))
    rollout.unbound = SimpleNamespace(
        route_navigator=None,
        geometry_navigation=False,
        gt_ego_trajectory=simple_trajectory,
        egomotion_context_start_us=0,
        render_start_timestamp_us=100_000,
        first_policy_timestamp_us=100_000,
        closed_loop_start_us=300_000,
        end_timestamp_us=1_000_000,
        force_gt_duration_us=200_000,
        control_timestep_us=100_000,
        first_camera_frame_ranges_us={
            "camera_front": range(70_000, 90_000),
            "camera_cross_left": range(75_000, 100_000),
        },
    )

    async def fake_apply_physics(trajectory: Trajectory) -> Trajectory:
        poses = [
            Pose(
                pose.vec3 + np.array([0.0, 0.0, 10.0], dtype=np.float32),
                pose.quat,
            )
            for pose in (trajectory.get_pose(i) for i in range(len(trajectory)))
        ]
        return Trajectory.from_poses(trajectory.timestamps_us, poses)

    rollout._apply_physics_to_trajectory = AsyncMock(side_effect=fake_apply_physics)

    blended = await rollout._build_force_gt_physics_blend_trajectory()

    assert blended.timestamps_us.tolist() == list(range(0, 1_100_000, 100_000))
    assert blended.positions[:, 2].tolist() == [
        0.0,
        0.0,
        5.0,
        10.0,
        10.0,
        10.0,
        10.0,
        10.0,
        10.0,
        10.0,
        10.0,
    ]


@pytest.mark.asyncio
async def test_force_gt_physics_blend_caps_huge_duration_to_rollout_end(
    simple_trajectory: Trajectory,
) -> None:
    rollout = cast(Any, object.__new__(EventBasedRollout))
    rollout.unbound = SimpleNamespace(
        route_navigator=None,
        geometry_navigation=False,
        gt_ego_trajectory=simple_trajectory,
        egomotion_context_start_us=0,
        render_start_timestamp_us=100_000,
        first_policy_timestamp_us=100_000,
        closed_loop_start_us=100_000_000_100_000,
        end_timestamp_us=300_000,
        force_gt_duration_us=100_000_000_000_000,
        control_timestep_us=100_000,
    )

    async def fake_apply_physics(trajectory: Trajectory) -> Trajectory:
        poses = [
            Pose(
                pose.vec3 + np.array([0.0, 0.0, 10.0], dtype=np.float32),
                pose.quat,
            )
            for pose in (trajectory.get_pose(i) for i in range(len(trajectory)))
        ]
        return Trajectory.from_poses(trajectory.timestamps_us, poses)

    rollout._apply_physics_to_trajectory = AsyncMock(side_effect=fake_apply_physics)

    blended = await rollout._build_force_gt_physics_blend_trajectory()

    assert blended.timestamps_us.tolist() == [0, 100_000, 200_000, 300_000]
    assert float(blended.positions[-1, 2]) < 0.001


@pytest.mark.asyncio
async def test_physics_window_of_recording_starting_at_zero_is_not_negative(
    simple_trajectory: Trajectory,
) -> None:
    rollout = cast(Any, object.__new__(EventBasedRollout))
    rollout.unbound = SimpleNamespace(
        physics_update_mode=PhysicsUpdateMode.EGO_ONLY,
        transform_ego_coords_ds_to_aabb=Pose.identity(),
        control_timestep_us=100_000,
        scene=SimpleNamespace(source=SimpleNamespace(source_id="clip")),
        ego_aabb=None,
    )
    rollout.physics = SimpleNamespace(
        ground_intersection=AsyncMock(return_value=(simple_trajectory, {}))
    )

    await rollout._apply_physics_to_trajectory(simple_trajectory)

    kwargs = rollout.physics.ground_intersection.call_args.kwargs
    assert int(simple_trajectory.timestamps_us[0]) == 0
    assert kwargs["delta_start_us"] == 0


@pytest.mark.asyncio
async def test_force_gt_physics_blend_zero_duration_is_noop() -> None:
    gt_trajectory = Trajectory.from_poses(
        np.array([0, 50_000, 100_000], dtype=np.uint64),
        [
            Pose(
                np.array([0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
            Pose(
                np.array([0.0, 10.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
            Pose(
                np.array([1.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
        ],
    )
    rollout = cast(Any, object.__new__(EventBasedRollout))
    rollout.unbound = SimpleNamespace(
        route_navigator=None,
        geometry_navigation=False,
        gt_ego_trajectory=gt_trajectory,
        egomotion_context_start_us=0,
        render_start_timestamp_us=100_000,
        first_policy_timestamp_us=100_000,
        closed_loop_start_us=100_000,
        end_timestamp_us=200_000,
        force_gt_duration_us=0,
        control_timestep_us=100_000,
    )
    rollout._apply_physics_to_trajectory = AsyncMock()

    blended = await rollout._build_force_gt_physics_blend_trajectory()

    rollout._apply_physics_to_trajectory.assert_not_awaited()
    assert blended.timestamps_us.tolist() == [0, 50_000, 100_000]
    np.testing.assert_array_equal(blended.positions, gt_trajectory.positions)


def test_force_gt_blend_replaces_seeded_ego_poses() -> None:
    rollout = cast(Any, object.__new__(EventBasedRollout))
    seeded = Trajectory.from_poses(
        np.array([0, 100_000, 166_665], dtype=np.uint64),
        [
            Pose(
                np.array([0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
            Pose(
                np.array([1.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
            Pose(
                np.array([2.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
        ],
    )
    blended = Trajectory.from_poses(
        np.array([0, 100_000, 166_665], dtype=np.uint64),
        [
            Pose(
                np.array([0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
            Pose(
                np.array([1.0, 0.0, 2.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
            Pose(
                np.array([2.0, 0.0, 4.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
        ],
    )
    dynamics = np.zeros((3, 12), dtype=np.float64)
    rollout.ego_trajectory = DynamicTrajectory.from_trajectory_and_dynamics(
        seeded, dynamics
    )
    rollout.ego_trajectory_estimate = rollout.ego_trajectory.clone()
    rollout.force_gt_ego_trajectory = blended

    rollout._apply_force_gt_blend_to_seeded_ego_trajectory()

    np.testing.assert_allclose(rollout.ego_trajectory.positions, blended.positions)
    np.testing.assert_allclose(
        rollout.ego_trajectory_estimate.positions, blended.positions
    )
