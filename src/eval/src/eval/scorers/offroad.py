# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import logging
from collections.abc import Sequence

import numpy as np
import shapely
import shapely.geometry
import shapely.ops
from alpasim_utils import geometry
from alpasim_utils.types import scene_from_proto
from shapely.geometry.base import BaseGeometry
from trajdata.maps import VectorMap, vec_map_elements

from eval.data import ActorPolygons, AggregationType, MetricReturn, SimulationResult
from eval.map_source import map_source_for
from eval.scenario_rules.core import Thresholds, load_annotations
from eval.scenario_rules.regions import Region
from eval.schema import EvalConfig
from eval.scorers.base import Scorer


def _get_center_line_yaw_at_projection(
    center_line: shapely.LineString, point: shapely.Point, eps: float = 0.01
) -> float:
    distance_along_line = center_line.project(point)
    point_ahead_xy = np.array(
        center_line.interpolate(
            min(distance_along_line + eps, center_line.length)
        ).coords
    ).squeeze()
    point_behind_xy = np.array(
        center_line.interpolate(max(distance_along_line - eps, 0)).coords
    ).squeeze()
    delta_xy = point_ahead_xy - point_behind_xy
    return np.arctan2(delta_xy[1], delta_xy[0])


def _repair_polygonal_geometry(geom: BaseGeometry) -> BaseGeometry:
    """Return valid polygonal geometry for map lanes.

    Some lane boundaries produce slightly self-intersecting rings. GEOS
    operations such as unary_union can throw TopologyException on those
    polygons, breaking evaluation, so we repair if needed before further
    processing.
    """
    if geom.is_valid:
        return geom

    repaired = shapely.make_valid(geom)
    if repaired.geom_type == "GeometryCollection":
        polygonal_parts = [
            part
            for part in repaired.geoms
            if part.geom_type in {"Polygon", "MultiPolygon"}
        ]
        if polygonal_parts:
            repaired = shapely.ops.unary_union(polygonal_parts)
        else:
            repaired = geom.buffer(0)

    if not repaired.is_valid:
        repaired = repaired.buffer(0)

    return repaired


def _get_lane_polygon(
    lane: vec_map_elements.RoadLane, road_width_m: float = 3.7
) -> BaseGeometry:
    if lane.left_edge is not None:
        return _repair_polygonal_geometry(
            shapely.Polygon(
                np.concatenate(
                    [
                        lane.left_edge.points[..., :2],
                        np.flip(lane.right_edge.points[..., :2], axis=0),
                    ],
                    axis=0,
                )
            )
        )
    else:
        return _repair_polygonal_geometry(
            shapely.LineString(lane.center.points[..., :2]).buffer(road_width_m / 2)
        )


# Restrict road-edge checks to the ego's elevation to avoid matching stacked roads.
MAX_ROAD_EDGE_ELEVATION_DELTA_M = 3.0
ROAD_EDGE_QUERY_DIST_M = 10.0


def _closest_road_edge_distance_2d(
    vec_map: VectorMap,
    ego_xyzh: np.ndarray,
    ego_polygon: BaseGeometry,
) -> float:
    """Return the 2D distance to the nearest road edge at the ego's elevation.

    Each edge's elevation is taken from its vertex nearest the ego in plan view.
    Returns ``inf`` when no nearby edge meets the elevation threshold.
    """
    ego_xyz = np.asarray(ego_xyzh[..., :3], dtype=float).reshape(3)
    ego_xy, ego_z = ego_xyz[:2], float(ego_xyz[2])

    closest_distance = float("inf")
    closest_3d = float("inf")
    closest_points: np.ndarray | None = None
    for road_edge in vec_map.get_road_edges_within(ego_xyz, ROAD_EDGE_QUERY_DIST_M):
        points = np.asarray(road_edge.polyline.points)
        nearest_vertex = int(
            np.argmin(np.linalg.norm(points[..., :2] - ego_xy, axis=-1))
        )
        if (
            abs(float(points[nearest_vertex, 2]) - ego_z)
            > MAX_ROAD_EDGE_ELEVATION_DELTA_M
        ):
            continue
        distance_3d = float(
            np.linalg.norm(points[nearest_vertex, :3].astype(float) - ego_xyz)
        )
        if distance_3d < closest_3d:
            closest_3d = distance_3d
            closest_points = points

    if closest_points is not None:
        closest_distance = shapely.geometry.LineString(
            closest_points[..., :2]
        ).distance(ego_polygon)

    return closest_distance


def _has_map_element_kdtree(
    vec_map: VectorMap,
    elem_type: vec_map_elements.MapElementType,
) -> bool:
    search_kdtrees = getattr(vec_map, "search_kdtrees", None)
    return search_kdtrees is not None and elem_type in search_kdtrees


def _compute_off_lane(
    vec_map: VectorMap,
    actor_polygons: ActorPolygons,
    ts: int,
    ego_pose: geometry.Pose,
) -> dict[
    str,
    float | list[vec_map_elements.RoadLane] | list[shapely.LineString] | list[float],
]:
    ego_xyzh = np.array([*ego_pose.vec3, ego_pose.yaw()])

    possible_current_lanes = (
        vec_map.get_current_lane(ego_xyzh, max_dist=6, max_heading_error=2 * np.pi)
        if vec_map.lanes
        else []
    )

    ego_polygon = actor_polygons.get_polygon_for_agent_at_time("EGO", ts)
    ego_yaw = actor_polygons.get_yaw_for_agent_at_time("EGO", ts)

    curr_lanes_containing_centroid = [
        lane
        for lane in possible_current_lanes
        if _get_lane_polygon(lane).contains(ego_polygon.centroid)
    ]

    curr_lanes_containing_polygon = [
        lane
        for lane in possible_current_lanes
        if _get_lane_polygon(lane).contains(ego_polygon)
    ]

    center_lines = [
        shapely.LineString(lane.center.points[..., :2])
        for lane in curr_lanes_containing_centroid
    ]

    center_line_yaws = [
        _get_center_line_yaw_at_projection(center_line, ego_polygon.centroid)
        for center_line in center_lines
    ]

    rel_ego_yaw_to_center_line = [
        center_line_yaw - ego_yaw for center_line_yaw in center_line_yaws
    ]

    return {
        "ego_xyzh": ego_xyzh,
        "ego_polygon": ego_polygon,
        "ego_yaw": ego_yaw,
        "possible_current_lanes": possible_current_lanes,
        "curr_lanes_containing_centroid": curr_lanes_containing_centroid,
        "center_lines": center_lines,
        "center_line_yaws": center_line_yaws,
        "rel_ego_yaw_to_center_line": rel_ego_yaw_to_center_line,
        "curr_lanes_containing_polygon": curr_lanes_containing_polygon,
    }


def _load_map_regions(annotations, result: SimulationResult) -> list[Region]:
    if not annotations:
        return []
    scene = scene_from_proto(result.session_metadata.scene)
    try:
        _, regions = load_annotations(
            annotations,
            scene.scene_key,
            scene.source.usdz_uuid,
        )
    except (OSError, KeyError, TypeError, ValueError):
        logging.getLogger(__name__).exception(
            "Cannot apply map annotations for %s", scene.scene_key
        )
        return []
    return regions


def _is_offroad(
    vec_map: VectorMap,
    ego_xyzh: np.ndarray,
    ego_polygon: BaseGeometry,
    *,
    possible_lanes: list[vec_map_elements.RoadLane],
    current_lanes_containing_polygon: list[vec_map_elements.RoadLane],
    lane_union: BaseGeometry | None,
    cushion_m: float = 0.0,
    drivable_areas: Sequence[Region] = (),
    timestamp_us: int,
    elevation_tolerance_m: float,
) -> bool:
    """Classify one ego pose with the lane-containment and road-edge contact rule.

    When a footprint touches a road edge, active drivable areas at the ego's elevation
    extend the nearby lane surface. Their union must cover the whole footprint.
    Sampled plans can also require a clearance from road edges. With a cushion,
    the surface must cover the footprint grown by that distance.
    """
    if current_lanes_containing_polygon:
        return False
    cushioned = ego_polygon.buffer(cushion_m) if cushion_m > 0.0 else ego_polygon
    if (
        lane_union is not None
        and len(possible_lanes) > 1
        and lane_union.contains(cushioned)
    ):
        return False
    if not _has_map_element_kdtree(vec_map, vec_map_elements.MapElementType.ROAD_EDGE):
        return False
    distance = _closest_road_edge_distance_2d(vec_map, ego_xyzh, ego_polygon)
    if distance >= max(1e-3, cushion_m):
        return False

    additions = [
        area.polygon
        for area in drivable_areas
        if area.active_at(timestamp_us, ego_xyzh[2], elevation_tolerance_m)
        and area.polygon.intersects(cushioned)
    ]
    if not additions:
        return True
    if lane_union is not None:
        additions.append(lane_union)
    return not shapely.union_all(additions).covers(cushioned)


class OffRoadScorer(Scorer):
    """Road-based metrics.

    Adds the following metrics:
    * offroad: Whether the ego vehicle is off the road at any point in time.
        NOTE: Determining being offroad is not as straightforward. We use a
        simplified approach here and only either there is a lane that fully
        covers the ego-polygon, or if we're not touching the road-edge.
        That misses cases where we outside the road, but never touch the
        road-edge, e.g. because the vehicle already started off-road.
    * off_lane: Whether the ego vehicle is on a lane with opposite direction.
        NOTE: Not a very useful metric, lots of false positives, e.g. on
        intersections.

    The map for each pose comes from ``eval.map_source``, chosen once per rollout:
    the static map, or the selected online-map snapshot (which also adds
    ``online_map_*`` selection diagnostics).
    """

    def __init__(self, cfg: EvalConfig) -> None:
        super().__init__(cfg)
        self.required = cfg.online_map.directory is not None

    def calculate(self, simulation_result: SimulationResult) -> list[MetricReturn]:
        """Score every pose with the same geometry rules, whatever the map source."""
        source = map_source_for(simulation_result, self.cfg.online_map)
        if source is None:
            raise ValueError("Offroad scoring needs a static or online map")
        timestamps = list(simulation_result.timestamps_us)
        offroad, wrong_lane, lane_boundary_dist = [], [], []
        valid, lane_valid = [], []
        ego_traj = simulation_result.actor_trajectories["EGO"]
        ego_poses = ego_traj.interpolate_poses_list(
            np.asarray(timestamps, dtype=np.uint64)
        )
        rules = self.cfg.scorers.scenario_rules
        regions = _load_map_regions(rules.annotations_path, simulation_result)
        drivable_areas = [r for r in regions if r.kind == "drivable_area"]
        tolerance = Thresholds(**rules.thresholds).max_elevation_delta_m
        for ts, ego_pose in zip(timestamps, ego_poses, strict=True):
            vec_map = source.map_at(int(ts), ego_pose)
            if vec_map is None:
                offroad.append(float("nan"))
                wrong_lane.append(float("nan"))
                lane_boundary_dist.append(float("nan"))
                valid.append(False)
                lane_valid.append(False)
                continue

            res = _compute_off_lane(
                vec_map, simulation_result.actor_polygons, ts, ego_pose
            )
            ego_polygon = res["ego_polygon"]
            possible_lanes = res["possible_current_lanes"]
            lane_union = shapely.ops.unary_union(
                [_get_lane_polygon(lane) for lane in possible_lanes]
            )
            has_lanes = bool(vec_map.lanes)
            offroad.append(
                _is_offroad(
                    vec_map,
                    res["ego_xyzh"],
                    ego_polygon,
                    possible_lanes=possible_lanes,
                    current_lanes_containing_polygon=res[
                        "curr_lanes_containing_polygon"
                    ],
                    lane_union=lane_union,
                    timestamp_us=int(ts),
                    drivable_areas=drivable_areas,
                    elevation_tolerance_m=tolerance,
                )
            )
            wrong_lane.append(
                bool(np.any(np.abs(res["rel_ego_yaw_to_center_line"]) > np.pi * 2 / 3))
                if has_lanes
                else float("nan")
            )
            lane_boundary_dist.append(
                ego_polygon.distance(lane_union.boundary)
                if lane_union.contains(ego_polygon)
                else (0.0 if has_lanes else float("nan"))
            )
            valid.append(True)
            lane_valid.append(has_lanes)

        return [
            MetricReturn(
                name="offroad",
                values=offroad,
                valid=valid,
                timestamps_us=timestamps,
                time_aggregation=AggregationType.MAX,
                invalid_is_unknown=True,
            ),
            MetricReturn(
                name="wrong_lane",
                values=wrong_lane,
                valid=lane_valid,
                timestamps_us=timestamps,
                time_aggregation=AggregationType.MAX,
            ),
            MetricReturn(
                name="min_distance_to_lane_boundary_m",
                values=lane_boundary_dist,
                valid=lane_valid,
                timestamps_us=timestamps,
                time_aggregation=AggregationType.MIN,
            ),
            *source.diagnostics(timestamps),
        ]
