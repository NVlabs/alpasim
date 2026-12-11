# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from omegaconf import MISSING


@dataclass
class DatabaseConfig:
    upload_metadata: bool = MISSING
    upload_leaderboard: bool = MISSING
    upload_full_metrics: bool = MISSING
    # Name of the table to store the unaggregated metrics.
    metrics_table_name: str | None = None
    # Name of the table to store the simulation execution metadata.
    sim_execution_table_name: str | None = None
    leaderboard_table_name: str | None = None


class EgoLoc(StrEnum):
    # Center of the ego vehicle in the BEV view.
    CENTER = "center"
    # Position of the ego vehicle at the bottom center of the BEV view.
    # If you choose this, make sure to set `rotate_map_to_ego` to `True`.
    BOTTOM_CENTER = "bottom_center"


class MapElements(StrEnum):
    ROAD_LANE_CENTER = "road_lane_center"
    ROAD_LANE_LEFT_EDGE = "road_lane_left_edge"
    ROAD_LANE_RIGHT_EDGE = "road_lane_right_edge"
    ROAD_EDGE = "road_edge"
    STOP_LINE = "stop_line"
    OTHER_LINE = "other_line"
    CROSSWALK = "crosswalk"
    ROAD_AREA = "road_area"
    ROAD_ISLAND = "road_island"
    PED_WALKWAY = "ped_walkway"
    TRAFFIC_SIGN = "traffic_sign"
    # The ground truth trajectory as line on the road.
    GT_LINESTRING = "gt_linestring"
    # A "ghost" car driving the ground truth trajectory.
    EGO_GT_GHOST_POLYGON = "ego_gt_ghost_polygon"
    # Selected and sampled trajectories.
    DRIVER_RESPONSES = "driver_responses"
    # The route passed to the EGO.
    ROUTE = "route"
    # All other agents in the scene.
    AGENTS = "agents"
    # Traffic model forecast trajectories for non-static agents.
    TRAFFIC_PREDICTIONS = "traffic_predictions"
    # Text labels for visible non-ego actor IDs.
    AGENT_IDS = "agent_ids"


class VideoLayout(StrEnum):
    # Default debug view: BEV map, camera, metrics.
    DEFAULT = "default"
    # Reasoning overlay view: first-person camera with reasoning text overlay
    #   + trajectory chart on right.
    REASONING_OVERLAY = "reasoning_overlay"


@dataclass
class MapVideoConfig:
    # Radius around ego.
    map_radius_m: float = MISSING
    # Where to place the ego in the map.
    ego_loc: EgoLoc = MISSING
    # Whether to rotate the map to the ego's yaw (forward = going up).
    rotate_map_to_ego: bool = MISSING
    # List of map elements to plot. If None, all elements will be plotted.
    map_elements_to_plot: list[MapElements] | None = None


@dataclass
class VideoRendererConfig:
    # Whether to render the video at all
    render_video: bool = MISSING
    # List of video layouts to render.
    video_layouts: list[VideoLayout] = MISSING
    # Which camera to render (logical id)
    camera_id_to_render: str = MISSING
    # Whether to overlay planner trajectories onto the camera view
    overlay_plans_on_camera: bool = True
    # Order and inclusion of metrics in the rendered table; None shows all metrics.
    metrics_table_entries: list[str] | None = None
    # Options for how to render the BEV map
    map_video: MapVideoConfig = MISSING
    # Only render every nth frame
    render_every_nth_frame: int = MISSING
    # Whether to generate a combined video from all the videos
    generate_combined_video: bool = MISSING
    # Speed factor for ffmpeg for the combined video (e.g. 0.5 = double speed)
    combined_video_speed_factor: float = MISSING
    # How often to refresh the reasoning text (in seconds). If None, refresh every frame.
    reasoning_text_refresh_interval_s: float = MISSING


class MinADEScorerTarget(StrEnum):
    # Compare to the trajectory taken during simulation. This makes sense if the
    # ego is not log following and can give an indication of how well the model
    # followed through on its plans.
    SELF = "self"
    # Compare to the ground truth trajectory. This only really makes sense if
    # the ego is log following.
    GT = "gt"


@dataclass
class MinADEScorerConfig:
    # Time deltas to compute the minADE for.
    time_deltas: list[float] = MISSING
    # Whether to include the z-coordinate in the computation.
    incl_z: bool = MISSING
    # Whether to compute the minADE compared to the ground truth or to the
    # trajectory taken during simulation.
    target: MinADEScorerTarget = MISSING


@dataclass
class PlanDeviationScorerConfig:
    incl_z: bool = MISSING
    # We use exponential decay to weight the contribution sooner timesteps more
    # than later timesteps when aggregating over one plan.
    avg_decay_rate: float = MISSING
    # Minimum number of timesteps to consider for plan consistency. If the
    # number of overlapping timesteps between prev. and current plan is less
    # than this, the plan consistency not be computed.
    min_timesteps: int = MISSING


@dataclass
class ImageScorerConfig:
    camera_logical_id: str = MISSING


@dataclass
class FrameQualityScorerConfig:
    camera_logical_id: str = "camera_front_wide_120fov"
    rpc_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if self.rpc_timeout_s <= 0:
            raise ValueError(
                f"rpc_timeout_s must be positive, got {self.rpc_timeout_s}"
            )


@dataclass
class OpenLoopCollisionScorerConfig:
    # Horizon in seconds: how far into each planned trajectory to check for
    # collisions against surrounding agents' recorded trajectories.
    horizon_s: float = MISSING


@dataclass
class ScenarioRulesScorerConfig:
    # Directory of optional artifact sidecars, or a required annotation file.
    # None disables the scorer. Paths are resolved relative to the eval process.
    annotations_path: str | None = None
    # Optional run-wide overrides for eval.scenario_rules.core.Thresholds.
    # For example, {"stop_speed_mps": 0.2} lowers the standstill threshold.
    # Omitted keys keep their defaults. See scenario_rules/README.md for units and meanings.
    thresholds: dict[str, float] = field(default_factory=dict)


@dataclass
class ScorersConfig:
    min_ade: MinADEScorerConfig = MISSING
    plan_deviation: PlanDeviationScorerConfig = MISSING
    image: ImageScorerConfig = MISSING
    open_loop_collision: OpenLoopCollisionScorerConfig = MISSING
    frame_quality: FrameQualityScorerConfig = field(
        default_factory=FrameQualityScorerConfig
    )
    scenario_rules: ScenarioRulesScorerConfig = field(
        default_factory=ScenarioRulesScorerConfig
    )


@dataclass
class MetricVehicleConfig:
    # Whether to round the shapely vehicle corners. Impacts video and metrics.
    # 0.0 is no rounding, 1.0 is half the width of the vehicle, i.e. the corner
    # radius is vehicle_corner_roundness * min_vehicle_side_length / 2.
    vehicle_corner_roundness: float = MISSING
    # 0.0 = no shrinkage, 1.0 = reduced to a point.
    vehicle_shrink_factor: float = MISSING


@dataclass
class MetricAggregationModifiersConfig:
    # Maximum distance to the ground truth trajectory to consider for metrics.
    max_dist_to_gt_trajectory: float = MISSING
    # Whether to remove timesteps before the ego is under policy control
    # (prerun / force-GT warmup phase).  Set to false for ground-truth
    # baseline runs where the entire trajectory is GT and no timesteps
    # should be discarded.
    remove_preengagement_timesteps: bool = True


@dataclass
class SceneScoreConfig:
    # Whether to compute scene scores (in the runtime's rollout return and in
    # results-summary.json).
    enabled: bool = True
    # Progress at or above this value receives full progress score.
    progress_saturation_threshold: float = 0.8
    # Short ground-truth clips receive full progress score.
    min_gt_distance_for_full_score_m: float = 5.0


@dataclass
class OnlineMapConfig:
    # Directory of exact-artifact online-map sidecars. Unset (default): every scene uses
    # its static USDZ map. Set: offroad scoring and the video map overlays pick the map
    # source per scene in this order:
    #   1. The scene's sidecar, if the directory has one. The sidecar takes precedence
    #      over the static map, even when the static map is usable.
    #   2. Otherwise the scene's static map. A scene with neither a sidecar nor a usable
    #      static map fails evaluation.
    # An ambiguous, mismatched or malformed sidecar always fails evaluation.
    directory: str | None = None
    # Each ego pose uses the snapshot recorded nearest the ego rig in XY, within this
    # distance and elevation difference; poses with none are unknown.
    max_distance_m: float = 5.0
    max_elevation_delta_m: float = 3.0
    # The previous snapshot stays selected while it is at most this much farther than
    # the nearest candidate.
    hysteresis_m: float = 0.25
    # Observations further apart belong to separate visits; when several visits match,
    # only the visit that continues the previous selection is used, else the pose is
    # ambiguous. Nominal 10 Hz observations (64 sampled artifacts).
    revisit_gap_us: int = 2_000_000


@dataclass
class PlanTrajectoryConfig:
    # Score every sampled trajectory of every policy tick (DriveResponse.debug_info.
    # sampled_trajectories) after the rollout and return the dense
    # plan/<channel>/k=<k>/h=<h> series (PlanTrajectoryScorer) in the rollout
    # return only: they stay out of metrics.parquet and the aggregated metrics. Offline
    # ASL evaluation has no rollout return and skips this scoring.
    enabled: bool = False
    # Label-only cushion: a planned footprint closer than this to the road edge counts as
    # off-road (ramping in over offroad_cushion_ramp_s). The executed-drive off-road metric
    # keeps the touch test. 0 disables it.
    offroad_cushion_m: float = 0.0
    # Seconds ahead over which the off-road label cushion grows from 0 to offroad_cushion_m.
    offroad_cushion_ramp_s: float = 1.0


@dataclass
class EvalConfig:
    # Whether evaluation is enabled. Set to false to skip eval during simulation.
    enabled: bool = True
    online_map: OnlineMapConfig = field(default_factory=OnlineMapConfig)
    plan_trajectories: PlanTrajectoryConfig = field(
        default_factory=PlanTrajectoryConfig
    )
    # Whether to aggregate evaluation results when one or more rollouts failed.
    allow_aggregation_with_failed_rollouts: bool = False
    # Whether to parse DriveResponse.debug_info.unstructured_debug_info.
    # This field is currently pickle-encoded by some internal drivers and should
    # be disabled for untrusted driver images.
    parse_unstructured_debug_info: bool = True
    # Configuration for scorers that have free parameters.
    scorers: ScorersConfig = MISSING
    aggregation_modifiers: MetricAggregationModifiersConfig = MISSING
    scene_score: SceneScoreConfig = MISSING
    # Number of processes to use for parallel processing of ASL reading and
    # metric computation.
    num_processes: int = MISSING
    database: DatabaseConfig = MISSING
    # Whether to render a video, what should be rendered and how.
    video: VideoRendererConfig = MISSING
    # Vector map params. Passed to trajdata.
    vec_map: dict[str, Any] = MISSING
    vehicle: MetricVehicleConfig = MISSING
