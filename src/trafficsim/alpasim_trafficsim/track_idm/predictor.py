# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Per-session track-based IDM prediction of every non-ego object."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from alpasim_grpc.v0 import traffic_pb2
from alpasim_trafficsim.catk.obstacle_classes import (
    OBSTACLE_CLASS_ID_TO_NAME,
    OBSTACLE_CLASS_NAME_TO_ID,
    obstacle_class_id_from_label,
)
from alpasim_utils.geometry import Pose, Trajectory, trajectory_from_grpc

from .config import TrackIdmConfig
from .conflicts import (
    PlannedTrajectory,
    bearing_within,
    first_conflict,
    inflated,
    oriented_boxes_overlap,
)
from .idm import MIN_GAP_M, idm_plan
from .profile import AgentState, converge_plan, on_reference
from .track import Track

EGO_OBJECT_ID = "EGO"
MIN_TRACK_LENGTH_M = 0.5
"""Objects whose logged path is shorter than this stay on replay."""
MIN_DESIRED_SPEED_MPS = 0.1
"""Floor of the IDM desired speed when the reference stands still."""


class TrafficRequestError(ValueError):
    """A simulate request the model cannot serve: a query off the step grid or an EGO history that misses the step."""


class AgentMode(StrEnum):
    REPLAY = "replay"
    CONVERGE = "converge"
    IDM = "idm"


@dataclass
class StepResult:
    trajectories: dict[str, Trajectory]
    """Poses at ``t_now + k dt`` per object in logged order; static objects carry one pose at the query time."""
    modes: dict[str, AgentMode]
    """Mode taken this step by every yielding agent present at ``t_now``."""


@dataclass
class _Agent:
    object_id: str
    logged: Trajectory
    track: Track
    size: tuple[float, float]
    is_static: bool
    yields: bool
    state: AgentState | None = None
    finished: bool = False


@dataclass
class _Candidate:
    """A present yielding agent with its desired plan, before the conflict pass."""

    agent: _Agent
    plan: PlannedTrajectory
    s_samples: np.ndarray
    v_samples: np.ndarray
    a_applied: float
    t_end_us: int | None
    mode: AgentMode
    distance_to_ego: float


def _pose_xy_yaw(pose: Pose) -> tuple[float, float, float]:
    x, y, _ = pose.vec3
    return float(x), float(y), float(pose.yaw())


def _hold_invalid(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Replace rows of invalid samples by the nearest valid row (forward, then backward fill)."""
    if valid.all():
        return values
    valid_indices = np.flatnonzero(valid)
    nearest = valid_indices[
        np.clip(
            np.searchsorted(valid_indices, np.arange(len(valid))),
            0,
            len(valid_indices) - 1,
        )
    ]
    previous = np.maximum.accumulate(np.where(valid, np.arange(len(valid)), -1))
    source = np.where(previous >= 0, previous, nearest)
    return values[source]


def _yaw_quaternions(yaw: np.ndarray) -> np.ndarray:
    quaternions = np.zeros((len(yaw), 4))
    quaternions[:, 2] = np.sin(0.5 * yaw)
    quaternions[:, 3] = np.cos(0.5 * yaw)
    return quaternions


def _extent(plan: PlannedTrajectory, pose_now: tuple[float, float, float]) -> float:
    """Farthest the plan's box reaches from the object's centre at ``t_now``: travel plus half diagonal."""
    reach = 0.0
    if plan.valid.any():
        offsets = plan.xy[plan.valid] - np.array(pose_now[:2])
        reach = float(np.max(np.hypot(offsets[:, 0], offsets[:, 1])))
    return reach + 0.5 * math.hypot(*plan.size)


class TrackIdmPredictor:
    """Advances every non-ego object of one session along its logged track.

    Each :meth:`step` moves the session from ``t_now`` to the query time
    ``t_now + dt`` and plans ``horizon_s`` ahead. Agents on their reference
    replay the log; yielding agents brake under the IDM when their plan would
    run into another object's plan and re-converge onto the log afterwards.
    """

    def __init__(
        self,
        config: TrackIdmConfig,
        *,
        logged_objects: Sequence[traffic_pb2.ObjectTrajectory],
        handover_time_us: int,
    ) -> None:
        unknown_classes = set(config.idm_classes) - set(OBSTACLE_CLASS_NAME_TO_ID)
        if unknown_classes:
            raise ValueError(
                f"idm_classes {sorted(unknown_classes)} are not obstacle classes "
                f"{sorted(OBSTACLE_CLASS_NAME_TO_ID)}"
            )
        self._cfg = config
        self._dt_us = int(config.time_step_us)
        if self._dt_us < 1:
            raise ValueError("time_step_us must be at least one microsecond")
        self._num_samples = round(config.horizon_s * 1e6 / self._dt_us)
        if self._num_samples < 1:
            raise ValueError("horizon_s must span at least one service step")
        self._headway_steps = round(config.headway_s * 1e6 / self._dt_us)
        self._bearing_rad = math.radians(config.bearing_deg)
        self._cushion_diagonal = config.cushion_m * math.sqrt(2.0)
        self._agents: list[_Agent] = []
        ego_size: tuple[float, float] | None = None
        for logged_object in logged_objects:
            size = (float(logged_object.aabb.size_x), float(logged_object.aabb.size_y))
            if logged_object.object_id == EGO_OBJECT_ID:
                ego_size = size
                continue
            logged = trajectory_from_grpc(logged_object.trajectory)
            if logged.is_empty():
                raise ValueError(
                    f"logged trajectory of {logged_object.object_id!r} has no poses"
                )
            track = Track(logged)
            obstacle_class = OBSTACLE_CLASS_ID_TO_NAME[
                obstacle_class_id_from_label(logged_object.label_class)
            ]
            self._agents.append(
                _Agent(
                    object_id=logged_object.object_id,
                    logged=logged,
                    track=track,
                    size=size,
                    is_static=bool(logged_object.is_static),
                    yields=(
                        not logged_object.is_static
                        and track.length >= MIN_TRACK_LENGTH_M
                        and obstacle_class in config.idm_classes
                    ),
                )
            )
        if ego_size is None:
            raise ValueError("logged_object_trajectories must include EGO")
        self._ego_size = ego_size
        self._current_ts_us = int(handover_time_us)
        """Time of the previous query: the handover until the first query is served."""
        self.mode_counters: dict[AgentMode, int] = {mode: 0 for mode in AgentMode}
        """Agent-steps spent in each mode since the session started."""
        self.logged_contacts: set[tuple[str, str]] = set()
        """Pairs whose logged boxes were in contact while both replayed, exempt from conflicts then."""

    def replay(self, query_ts_us: int) -> dict[str, Trajectory]:
        """The logged pose of every object at ``query_ts_us``, for requests at or before handover.

        The first step is counted from the last replayed query, so a handover
        that is off the query grid does not shift the step cadence.

        Static objects fall back to their first logged pose outside the log's
        time range; other objects are absent there.
        """
        query_ts_us = int(query_ts_us)
        self._current_ts_us = query_ts_us
        sample_ts_us = np.array([query_ts_us], dtype=np.uint64)
        outputs: dict[str, Trajectory] = {}
        for agent in self._agents:
            if agent.is_static:
                outputs[agent.object_id] = Trajectory.from_poses(
                    sample_ts_us, [self._static_pose(agent.logged, query_ts_us)]
                )
            elif query_ts_us in agent.logged.time_range_us:
                outputs[agent.object_id] = agent.logged.interpolate(sample_ts_us)
        return outputs

    def step(
        self,
        closed_loop_trajectories: Mapping[str, Trajectory],
        query_ts_us: int,
    ) -> StepResult:
        """Advance the session to ``query_ts_us``: one service step after the previous query or the handover."""
        query_ts_us = int(query_ts_us)
        if query_ts_us != self._current_ts_us + self._dt_us:
            raise TrafficRequestError(
                f"query time {query_ts_us} must be one step ({self._dt_us} us) after "
                f"the previous query or handover {self._current_ts_us}"
            )
        t_now_us = query_ts_us - self._dt_us
        sample_ts_us = t_now_us + self._dt_us * np.arange(1, self._num_samples + 1)

        ego_plan, ego_now = self._predict_ego(
            closed_loop_trajectories[EGO_OBJECT_ID],
            t_now_us=t_now_us,
            query_ts_us=query_ts_us,
        )
        table: dict[str, PlannedTrajectory] = {EGO_OBJECT_ID: ego_plan}
        poses_now: dict[str, tuple[float, float, float]] = {EGO_OBJECT_ID: ego_now}
        extents: dict[str, float] = {EGO_OBJECT_ID: _extent(ego_plan, ego_now)}
        # Objects whose table entry is their logged pose this step.
        logged_now: set[str] = set()
        outputs: dict[str, Trajectory] = {}
        candidates: list[_Candidate] = []

        for agent in self._agents:
            if agent.is_static:
                pose = self._static_pose(agent.logged, query_ts_us)
                outputs[agent.object_id] = Trajectory.from_poses(
                    np.array([query_ts_us], dtype=np.uint64), [pose]
                )
                x, y, yaw = _pose_xy_yaw(pose)
                table[agent.object_id] = PlannedTrajectory(
                    object_id=agent.object_id,
                    xy=np.tile([x, y], (self._num_samples, 1)),
                    yaw=np.full(self._num_samples, yaw),
                    velocity=np.zeros((self._num_samples, 2)),
                    valid=np.ones(self._num_samples, dtype=bool),
                    size=agent.size,
                )
                poses_now[agent.object_id] = (x, y, yaw)
                extents[agent.object_id] = 0.5 * math.hypot(*agent.size)
                logged_now.add(agent.object_id)
                continue
            if agent.finished:
                continue

            t_end_us: int | None = None
            if agent.yields:
                if agent.state is None:
                    agent.state = AgentState(
                        agent.track.s_ref(t_now_us), agent.track.v_ref(t_now_us), 0.0
                    )
                if on_reference(
                    agent.state, agent.track, t_now_us, self._cfg.convergence
                ):
                    plan, trajectory = self._replay_plan(agent, sample_ts_us)
                    pose_now = self._logged_pose_now(agent.logged, t_now_us)
                    s_samples = agent.track.s_ref(sample_ts_us)
                    v_samples = agent.track.v_ref(sample_ts_us)
                    a_applied = 0.0
                    mode = AgentMode.REPLAY
                else:
                    s_samples, v_samples, a_applied, t_end_us = converge_plan(
                        agent.state,
                        agent.track,
                        t_now_us=t_now_us,
                        dt_us=self._dt_us,
                        num_samples=self._num_samples,
                        cfg=self._cfg.convergence,
                    )
                    plan, trajectory = self._track_plan(
                        agent, s_samples, v_samples, sample_ts_us
                    )
                    x, y, _, yaw = agent.track.pose_at_s(agent.state.s)
                    pose_now = (float(x), float(y), float(yaw))
                    mode = AgentMode.CONVERGE
            else:
                plan, trajectory = self._replay_plan(agent, sample_ts_us)
                pose_now = self._logged_pose_now(agent.logged, t_now_us)

            if trajectory is not None:
                outputs[agent.object_id] = trajectory
            if pose_now is None:
                # Not in the scene at t_now: nothing can disturb it, so it rides the reference.
                if agent.yields:
                    self._commit(
                        agent,
                        AgentMode.REPLAY,
                        s_samples,
                        v_samples,
                        a_applied,
                        query_ts_us,
                    )
                continue
            table[agent.object_id] = plan
            poses_now[agent.object_id] = pose_now
            extents[agent.object_id] = _extent(plan, pose_now)
            if not agent.yields or mode is AgentMode.REPLAY:
                logged_now.add(agent.object_id)
            if agent.yields:
                candidates.append(
                    _Candidate(
                        agent=agent,
                        plan=plan,
                        s_samples=s_samples,
                        v_samples=v_samples,
                        a_applied=a_applied,
                        t_end_us=t_end_us,
                        mode=mode,
                        distance_to_ego=math.hypot(
                            pose_now[0] - ego_now[0], pose_now[1] - ego_now[1]
                        ),
                    )
                )

        modes: dict[str, AgentMode] = {}
        for candidate in sorted(candidates, key=lambda c: c.distance_to_ego):
            agent = candidate.agent
            assert agent.state is not None
            pose_now = poses_now[agent.object_id]
            on_log = candidate.mode is AgentMode.REPLAY
            partners = self._partners_ahead(
                agent.object_id, table, poses_now, extents, logged_now, on_log=on_log
            )
            conflict = first_conflict(
                candidate.plan,
                partners,
                cushion_m=self._cfg.cushion_m,
                headway_steps=0 if on_log else self._headway_steps,
            )
            if conflict is None:
                self._commit(
                    agent,
                    candidate.mode,
                    candidate.s_samples,
                    candidate.v_samples,
                    candidate.a_applied,
                    query_ts_us,
                    t_end_us=candidate.t_end_us,
                )
                modes[agent.object_id] = candidate.mode
                continue

            s_now = agent.state.s
            s_free = (
                s_now
                if conflict.sample == 0
                else candidate.s_samples[conflict.sample - 1]
            )
            heading = candidate.plan.yaw[conflict.sample]
            leader_speed = max(
                float(
                    conflict.partner.velocity[conflict.partner_sample]
                    @ np.array([math.cos(heading), math.sin(heading)])
                ),
                0.0,
            )
            s_samples, v_samples, a_applied = idm_plan(
                s=s_now,
                v=agent.state.v,
                s_conflict=s_now + max(s_free - s_now, MIN_GAP_M),
                leader_speed=leader_speed,
                v_desired=max(agent.track.v_ref(t_now_us), MIN_DESIRED_SPEED_MPS),
                dt_us=self._dt_us,
                num_samples=self._num_samples,
                cfg=self._cfg.idm,
            )
            plan, trajectory = self._track_plan(
                agent, s_samples, v_samples, sample_ts_us
            )
            table[agent.object_id] = plan
            extents[agent.object_id] = _extent(plan, pose_now)
            logged_now.discard(agent.object_id)
            if trajectory is None:
                outputs.pop(agent.object_id, None)
            else:
                outputs[agent.object_id] = trajectory
            self._commit(
                agent, AgentMode.IDM, s_samples, v_samples, a_applied, query_ts_us
            )
            modes[agent.object_id] = AgentMode.IDM

        for mode in modes.values():
            self.mode_counters[mode] += 1
        self._current_ts_us = query_ts_us
        return StepResult(
            trajectories={
                agent.object_id: outputs[agent.object_id]
                for agent in self._agents
                if agent.object_id in outputs
            },
            modes=modes,
        )

    def _partners_ahead(
        self,
        object_id: str,
        table: Mapping[str, PlannedTrajectory],
        poses_now: Mapping[str, tuple[float, float, float]],
        extents: Mapping[str, float],
        logged_now: set[str],
        *,
        on_log: bool,
    ) -> list[PlannedTrajectory]:
        """Plans of the objects within the bearing cone that can reach the agent's cushioned plan.

        While the agent replays, partners that also replay and whose logged box
        already touches the agent's cushioned box at ``t_now`` (articulated
        vehicles, tight logged queues) are not conflicts: the log is trusted.
        """
        x, y, yaw = poses_now[object_id]
        cushioned = inflated(table[object_id].size, self._cfg.cushion_m)
        reach = extents[object_id] + self._cushion_diagonal
        near: list[str] = []
        for other_id, (px, py, _) in poses_now.items():
            if other_id == object_id:
                continue
            if math.hypot(px - x, py - y) > reach + extents[other_id]:
                continue
            if bearing_within(x, y, yaw, px, py, self._bearing_rad):
                near.append(other_id)
        if on_log:
            half_diagonal = 0.5 * math.hypot(*cushioned)
            logged_near = [
                other_id
                for other_id in near
                if other_id in logged_now
                and math.hypot(poses_now[other_id][0] - x, poses_now[other_id][1] - y)
                <= half_diagonal + 0.5 * math.hypot(*table[other_id].size)
            ]
            if logged_near:
                touching = oriented_boxes_overlap(
                    np.tile([x, y], (len(logged_near), 1)),
                    np.full(len(logged_near), yaw),
                    cushioned,
                    np.array([poses_now[other_id][:2] for other_id in logged_near]),
                    np.array([poses_now[other_id][2] for other_id in logged_near]),
                    np.array([table[other_id].size for other_id in logged_near]),
                )
                for other_id in (
                    other_id
                    for other_id, touches in zip(logged_near, touching)
                    if touches
                ):
                    self.logged_contacts.add(tuple(sorted((object_id, other_id))))
                    near.remove(other_id)
        return [table[other_id] for other_id in near]

    def _commit(
        self,
        agent: _Agent,
        mode: AgentMode,
        s_samples: np.ndarray,
        v_samples: np.ndarray,
        a_applied: float,
        query_ts_us: int,
        *,
        t_end_us: int | None = None,
    ) -> None:
        if mode is AgentMode.REPLAY:
            agent.state = AgentState(
                agent.track.s_ref(query_ts_us), agent.track.v_ref(query_ts_us), 0.0
            )
            return
        # An IDM step leaves no end time, so the next converge step anchors a new one.
        agent.state = AgentState(
            float(s_samples[0]), float(v_samples[0]), float(a_applied), t_end_us
        )
        _, end_ts_us = agent.logged.get_time_range_tuple()
        if agent.state.s >= agent.track.length and query_ts_us >= end_ts_us:
            agent.finished = True

    def _predict_ego(
        self,
        ego_trajectory: Trajectory,
        *,
        t_now_us: int,
        query_ts_us: int,
    ) -> tuple[PlannedTrajectory, tuple[float, float, float]]:
        """Constant-velocity ego from its two most recent poses, heading held."""
        try:
            pose_now = ego_trajectory.interpolate_pose(t_now_us)
            pose_query = ego_trajectory.interpolate_pose(query_ts_us)
        except ValueError as exc:
            raise TrafficRequestError(
                f"EGO trajectory must cover {t_now_us} and {query_ts_us} us"
            ) from exc
        xy_now = pose_now.vec3[:2].astype(np.float64)
        xy_query = pose_query.vec3[:2].astype(np.float64)
        velocity = (xy_query - xy_now) / (self._dt_us / 1e6)
        offsets = (self._dt_us / 1e6) * np.arange(self._num_samples)[:, None]
        plan = PlannedTrajectory(
            object_id=EGO_OBJECT_ID,
            xy=xy_query + offsets * velocity,
            yaw=np.full(self._num_samples, float(pose_query.yaw())),
            velocity=np.tile(velocity, (self._num_samples, 1)),
            valid=np.ones(self._num_samples, dtype=bool),
            size=self._ego_size,
        )
        return plan, _pose_xy_yaw(pose_now)

    @staticmethod
    def _static_pose(logged: Trajectory, query_ts_us: int) -> Pose:
        if query_ts_us in logged.time_range_us:
            return logged.interpolate_pose(query_ts_us)
        return logged.first_pose

    @staticmethod
    def _logged_pose_now(
        logged: Trajectory, t_now_us: int
    ) -> tuple[float, float, float] | None:
        if t_now_us not in logged.time_range_us:
            return None
        return _pose_xy_yaw(logged.interpolate_pose(t_now_us))

    def _replay_plan(
        self, agent: _Agent, sample_ts_us: np.ndarray
    ) -> tuple[PlannedTrajectory, Trajectory | None]:
        """The logged poses at the sample times inside the log's time range."""
        start_us, end_us = agent.logged.get_time_range_tuple()
        valid = (sample_ts_us >= start_us) & (sample_ts_us < end_us)
        xy = np.zeros((self._num_samples, 2))
        yaw = np.zeros(self._num_samples)
        velocity = np.zeros((self._num_samples, 2))
        trajectory = None
        if valid.any():
            trajectory = agent.logged.interpolate(sample_ts_us[valid].astype(np.uint64))
            xy[valid] = trajectory.positions[:, :2]
            yaw[valid] = trajectory.yaws
            if int(valid.sum()) >= 2:
                velocity[valid] = np.gradient(xy[valid], self._dt_us / 1e6, axis=0)
            xy = _hold_invalid(xy, valid)
            yaw = _hold_invalid(yaw, valid)
            velocity = _hold_invalid(velocity, valid)
        plan = PlannedTrajectory(
            object_id=agent.object_id,
            xy=xy,
            yaw=yaw,
            velocity=velocity,
            valid=valid,
            size=agent.size,
        )
        return plan, trajectory

    def _track_plan(
        self,
        agent: _Agent,
        s_samples: np.ndarray,
        v_samples: np.ndarray,
        sample_ts_us: np.ndarray,
    ) -> tuple[PlannedTrajectory, Trajectory | None]:
        """Poses along the track at the planned arc lengths; samples past the track end after the log end are gone."""
        x, y, z, yaw = agent.track.pose_at_s(s_samples)
        _, end_ts_us = agent.logged.get_time_range_tuple()
        valid = (s_samples < agent.track.length) | (sample_ts_us < end_ts_us)
        headings = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
        plan = PlannedTrajectory(
            object_id=agent.object_id,
            xy=np.stack([x, y], axis=-1),
            yaw=yaw,
            velocity=v_samples[:, None] * headings,
            valid=valid,
            size=agent.size,
        )
        if not valid.any():
            return plan, None
        trajectory = Trajectory(
            sample_ts_us[valid].astype(np.uint64),
            np.stack([x, y, z], axis=-1)[valid],
            _yaw_quaternions(yaw[valid]),
        )
        return plan, trajectory
