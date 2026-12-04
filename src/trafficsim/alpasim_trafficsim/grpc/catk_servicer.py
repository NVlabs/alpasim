# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Traffic service backed by CATK: USDZ scene, map preprocessing and SMART inference."""

import math
from typing import Any, Optional

from alpasim_grpc.v0 import traffic_pb2
from alpasim_runtime.worker.artifact_cache import make_artifact_loader
from alpasim_trafficsim.catk.scene_adapter import (
    CATKSceneAdapter,
    preprocess_runtime_map,
)
from alpasim_trafficsim.grpc.catk_predictor import (
    CatkPredictionUnavailableError,
    CATKTrafficPredictor,
)
from alpasim_trafficsim.grpc.config import CatkConfig, CatkLoaderConfig
from alpasim_trafficsim.grpc.pipeline.env_builder import (
    InsufficientEgoTrajectoryError,
    ensure_time_axis_length,
    populate_ego_future_from_trajectory,
)
from alpasim_trafficsim.grpc.pipeline.response_builder import build_simulation_response
from alpasim_trafficsim.grpc.service_structures import SessionState, SimEnvData
from alpasim_trafficsim.grpc.servicer import TrafficServiceServicer
from alpasim_trafficsim.grpc.session import factory
from alpasim_trafficsim.grpc.session.history import (
    build_resampled_env_data,
    merge_env_step_trajectories,
)
from alpasim_trafficsim.grpc.session.updates import merge_object_trajectory_updates
from alpasim_utils.geometry import trajectory_from_grpc
from alpasim_utils.scene_artifact_headers import artifact_path_from_metadata
from alpasim_utils.scene_data_source import SceneDataSource
from loguru import logger

import grpc


def _gap_seconds(later_us: int | None, earlier_us: int | None) -> float | None:
    if later_us is None or earlier_us is None:
        return None
    return (int(later_us) - int(earlier_us)) / 1e6


def _prediction_step_count(actions: dict[str, Any], *, fallback: int) -> int:
    pred_xyz = actions.get("agent_future_xyz")
    if pred_xyz is None or not hasattr(pred_xyz, "shape") or len(pred_xyz.shape) < 2:
        return fallback
    return max(int(pred_xyz.shape[1]), fallback)


def preprocess_session_map(
    env_data: SimEnvData,
    *,
    loader_cfg: CatkLoaderConfig,
    minimum_history_length: int,
) -> None:
    """Apply TarCache-style runtime map preprocessing in place."""
    curr_t = int(env_data["env"].get("curr_t", minimum_history_length - 1))
    curr_t = max(curr_t, 0)
    preprocess_runtime_map(
        env_data["map"],
        ego_xyz=env_data["ego"]["xyz"][: curr_t + 1],
        agents_xyz=env_data["agents"]["xyz"][:, : curr_t + 1],
        agents_valid_mask=env_data["agents"]["valid_mask"][:, : curr_t + 1],
        map_element_names=loader_cfg.map_element_names,
        map_polyline_filter_mode=loader_cfg.map_polyline_filter_mode,
        map_max_pts_to_ego_distance=loader_cfg.map_max_pts_to_ego_distance,
        map_polyline_number_control_mode=loader_cfg.map_polyline_number_control_mode,
        map_adv_max_lane_polylines_num=loader_cfg.map_adv_max_lane_polylines_num,
        map_adv_max_road_boundary_num=loader_cfg.map_adv_max_road_boundary_num,
        map_adv_max_other_polylines_num=loader_cfg.map_adv_max_other_polylines_num,
    )


class PredictionHorizonExceededError(ValueError):
    """Raised when a request advances beyond CATK's fixed prediction horizon."""


class CatkTrafficServicer(TrafficServiceServicer[SessionState]):
    def __init__(
        self,
        server: Optional[grpc.Server] = None,
        *,
        catk_config: CatkConfig,
        service_version: str = "simple-traffic-service",
    ) -> None:
        super().__init__(server, service_version=service_version)
        self._time_step_s = catk_config.loader.time_step
        self._dt_us = round(self._time_step_s * 1e6)
        self._loader_cfg = catk_config.loader
        self._prediction_steps = self._loader_cfg.prediction_steps
        if self._prediction_steps < 1:
            raise ValueError("catk.loader.prediction_steps must be at least 1")
        self._minimum_history_length = self._loader_cfg.num_history_steps
        # Clips load on first use from the artifact path each session request
        # names, so startup does not scan the sceneset.
        self._load_artifact = make_artifact_loader(smooth_trajectories=False)
        self._scene_adapter = CATKSceneAdapter(
            num_history_steps=self._loader_cfg.num_history_steps,
            motion_stepsize=self._loader_cfg.time_step,
            map_distance_x=self._loader_cfg.map_distance_x,
            map_distance_y=self._loader_cfg.map_distance_y,
            map_polyline_length_k=self._loader_cfg.map_polyline_length_k,
            map_resample_interval_m=self._loader_cfg.map_resample_interval_m,
        )
        self._catk_predictor = CATKTrafficPredictor(catk_config)

    def _load_data_source(self, clip_id: str, artifact_path: str) -> SceneDataSource:
        artifact = self._load_artifact(artifact_path)
        if artifact.scene_id != clip_id:
            raise ValueError(
                f"Artifact {artifact_path} holds clip {artifact.scene_id}, not {clip_id}"
            )
        return artifact

    def _preprocess_session_map(self, env_data: SimEnvData) -> None:
        preprocess_session_map(
            env_data,
            loader_cfg=self._loader_cfg,
            minimum_history_length=self._minimum_history_length,
        )

    def _future_step_indices_from_history_window(
        self,
        *,
        current_step_idx: int,
        current_ts_us: int,
        query_ts_us: int,
    ) -> list[int]:
        if query_ts_us <= current_ts_us:
            return []
        num_future_steps = math.ceil((query_ts_us - current_ts_us) / self._dt_us)
        return list(
            range(current_step_idx + 1, current_step_idx + num_future_steps + 1)
        )

    def _build_session(
        self,
        request: traffic_pb2.TrafficSessionRequest,
        context: grpc.ServicerContext,
    ) -> SessionState | None:
        try:
            # TrafficService's wire schema names the clip ID scene_id.
            artifact_path = artifact_path_from_metadata(
                context.invocation_metadata(), request.scene_id
            )
            data_source = self._load_data_source(request.scene_id, artifact_path)
            base_env_data = self._scene_adapter.load(data_source)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(
                f"scene_id {request.scene_id!r} could not be loaded: {exc}"
            )
            return None

        try:
            session_state = factory.build_session_state(
                request,
                base_env_data=base_env_data,
                dt_us=self._dt_us,
                minimum_history_length=self._minimum_history_length,
            )
            self._preprocess_session_map(session_state.env_data)
        except (KeyError, ValueError) as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(f"could not build session from request: {exc}")
            return None
        return session_state

    def _log_session_started(
        self,
        request: traffic_pb2.TrafficSessionRequest,
        session_state: SessionState,
    ) -> None:
        first_ego_pose_ts_us = factory.first_ego_pose_ts_us(
            session_state.closed_loop_trajectories
        )
        initial_ts_us = session_state.current_ts_us
        num_static_agents = sum(
            bool(v) for v in session_state.env_data["env"].get("agent_is_static", [])
        )
        logger.info(
            "start_session: session={} scene_id={} initial_ts_us={} first_ego_pose_ts_us={} "
            "handover_time_us={} handover_minus_first_ego_s={} "
            "handover_minus_initial_s={} initial_minus_first_ego_s={} "
            "random_seed={} num_logged_objects={} num_static_agents={}",
            request.session_uuid,
            request.scene_id,
            initial_ts_us,
            first_ego_pose_ts_us,
            session_state.handover_time_us,
            _gap_seconds(session_state.handover_time_us, first_ego_pose_ts_us),
            _gap_seconds(session_state.handover_time_us, initial_ts_us),
            _gap_seconds(initial_ts_us, first_ego_pose_ts_us),
            request.random_seed,
            len(request.logged_object_trajectories),
            num_static_agents,
        )

    def _log_session_closed(
        self, session_uuid: str, session_state: SessionState
    ) -> None:
        logger.info("close_session: session={}", session_uuid)

    def _apply_model_predictions(
        self,
        *,
        session_state: SessionState,
        future_step_indices: list[int],
    ) -> list[int]:
        if not future_step_indices:
            return []
        if len(future_step_indices) > self._prediction_steps:
            raise PredictionHorizonExceededError(
                "traffic request requires "
                f"{len(future_step_indices)} future steps, but CATK is configured "
                f"for {self._prediction_steps} prediction steps"
            )

        env_data = session_state.env_data
        current_step_idx = int(env_data["env"].get("curr_t", 0))
        actions = self._catk_predictor.run_inference(env_data)

        forecast_steps = _prediction_step_count(
            actions,
            fallback=self._prediction_steps,
        )
        forecast_step_indices = list(
            range(current_step_idx + 1, current_step_idx + forecast_steps + 1)
        )
        for step_idx in forecast_step_indices:
            ensure_time_axis_length(env_data, step_idx)
        applied_step_indices = self._catk_predictor.apply_predictions_to_env(
            session_state,
            future_step_indices=forecast_step_indices,
            actions=actions,
        )
        if applied_step_indices is None:
            applied_step_indices = forecast_step_indices
        env_data["env"]["curr_t"] = future_step_indices[-1]
        return list(applied_step_indices)

    def _simulate_logged_replay(
        self,
        *,
        session_state: SessionState,
        session_uuid: str,
        query_ts_us: int,
    ) -> traffic_pb2.TrafficReturn:
        env_data = build_resampled_env_data(
            session_state,
            end_ts_us=query_ts_us,
            history_steps=self._minimum_history_length,
            dt_us=self._dt_us,
        )
        session_state.env_data = env_data
        result, _response_current_ts_us = build_simulation_response(
            session_uuid=session_uuid,
            env_data=env_data,
            query_ts_us=query_ts_us,
            future_step_indices=[],
            dt_us=self._dt_us,
            minimum_history_length=self._minimum_history_length,
        )
        session_state.current_ts_us = int(query_ts_us)
        return result

    def _simulate_session(
        self,
        request: traffic_pb2.TrafficRequest,
        context: grpc.ServicerContext,
        session_state: SessionState,
    ) -> traffic_pb2.TrafficReturn:
        query_ts_us = request.time_query_us
        merge_object_trajectory_updates(
            session_state.closed_loop_trajectories,
            request.object_trajectory_updates,
        )

        if query_ts_us <= session_state.handover_time_us:
            return self._simulate_logged_replay(
                session_state=session_state,
                session_uuid=request.session_uuid,
                query_ts_us=query_ts_us,
            )

        request_update_trajectories = {
            update.object_id: trajectory_from_grpc(update.trajectory)
            for update in request.object_trajectory_updates
        }
        history_end_ts_us = int(session_state.current_ts_us)
        if history_end_ts_us < session_state.handover_time_us < int(query_ts_us):
            history_end_ts_us = session_state.handover_time_us

        try:
            env_data = build_resampled_env_data(
                session_state,
                end_ts_us=history_end_ts_us,
                history_steps=self._minimum_history_length,
                dt_us=self._dt_us,
            )
            session_state.env_data = env_data
            current_step_idx = self._minimum_history_length - 1

            future_step_indices = self._future_step_indices_from_history_window(
                current_step_idx=current_step_idx,
                current_ts_us=history_end_ts_us,
                query_ts_us=query_ts_us,
            )
            ego_trajectory = (
                request_update_trajectories.get("EGO")
                or session_state.closed_loop_trajectories["EGO"]
            )
            populate_ego_future_from_trajectory(
                env_data,
                ego_trajectory,
                current_step_idx=current_step_idx,
                requested_timestamp_us=query_ts_us,
                future_step_indices=future_step_indices,
                dt_us=self._dt_us,
            )

            forecast_step_indices = self._apply_model_predictions(
                session_state=session_state,
                future_step_indices=future_step_indices,
            )

            result, _response_current_ts_us = build_simulation_response(
                session_uuid=request.session_uuid,
                env_data=env_data,
                query_ts_us=query_ts_us,
                future_step_indices=future_step_indices,
                forecast_step_indices=forecast_step_indices,
                dt_us=self._dt_us,
                minimum_history_length=self._minimum_history_length,
            )
            merge_env_step_trajectories(
                session_state.closed_loop_trajectories,
                env_data,
                step_indices=future_step_indices,
                dt_us=self._dt_us,
                include_ego=True,
            )
            merge_env_step_trajectories(
                session_state.closed_loop_trajectories,
                env_data,
                step_indices=forecast_step_indices,
                dt_us=self._dt_us,
                include_ego=False,
            )
            merge_object_trajectory_updates(
                session_state.closed_loop_trajectories,
                result.object_trajectory_updates,
            )
        except CatkPredictionUnavailableError as exc:
            logger.warning(
                "simulate rejected: session={} query_ts_us={} reason={}",
                request.session_uuid,
                query_ts_us,
                exc,
            )
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
            return traffic_pb2.TrafficReturn()
        except (InsufficientEgoTrajectoryError, PredictionHorizonExceededError) as exc:
            logger.warning(
                "simulate rejected: session={} query_ts_us={} reason={}",
                request.session_uuid,
                query_ts_us,
                exc,
            )
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return traffic_pb2.TrafficReturn()
        except Exception as exc:  # noqa: BLE001 - surface as a gRPC status
            logger.exception(
                "simulate failed: session={} query_ts_us={}",
                request.session_uuid,
                query_ts_us,
            )
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"simulation step failed: {exc}")
            return traffic_pb2.TrafficReturn()

        session_state.current_ts_us = int(query_ts_us)
        return result

    @property
    def _minimum_history_length_us(self) -> int:
        return self._minimum_history_length * self._dt_us
