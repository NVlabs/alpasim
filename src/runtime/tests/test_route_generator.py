# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import math
from unittest.mock import MagicMock

import numpy as np
import pytest
from alpasim_runtime.config import RouteGeneratorType
from alpasim_runtime.route_generator import (
    RouteGenerator,
    RouteGeneratorMap,
    RouteGeneratorRecorded,
)
from alpasim_utils.artifact import Artifact
from alpasim_utils.geometry import Polyline, Pose
from tests.fixtures import sample_artifact  # noqa: F401
from trajdata.maps.vec_map_elements import Polyline as MapPolyline

COS_THETA = math.cos(math.radians(30))
SIN_THETA = math.sin(math.radians(30))
STEP = 1.0
IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _make_pose(vec3: np.ndarray) -> Pose:
    """Create a Pose with identity rotation from a 3D position."""
    return Pose(np.asarray(vec3, dtype=np.float32), IDENTITY_QUAT)


@pytest.fixture
def rig_waypoints_in_local():
    # create a set of waypoints that form a straight line at 30 degrees from the x-axis
    num_waypoints = 100
    waypoints = np.zeros((num_waypoints, 3))
    for i in range(num_waypoints):
        waypoints[i] = np.array([COS_THETA * i * STEP, SIN_THETA * i * STEP, 0.0])
    return waypoints


def test_route_generator_invalid_waypoints():
    with pytest.raises(ValueError):
        RouteGeneratorRecorded(np.zeros((1, 3)))


def test_route_generator_none_skips_waypoint_validation():
    route_generator = RouteGenerator.create(
        np.zeros((1, 3)),
        vector_map=MagicMock(),
        route_generator_type=RouteGeneratorType.NONE,
    )

    assert route_generator is None


def test_route_generator_invalid_route_start_offset(rig_waypoints_in_local):
    with pytest.raises(ValueError, match="route_start_offset_m"):
        RouteGeneratorRecorded(rig_waypoints_in_local, route_start_offset_m=-1.0)


def test_route_generator_nominal_from_origin(rig_waypoints_in_local):
    route_generator = RouteGeneratorRecorded(rig_waypoints_in_local)

    pose_local_to_rig = _make_pose(np.array([0.0, 0.0, 0.0]))
    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    waypoints_rig = route_rig.waypoints

    assert waypoints_rig[0] == pytest.approx(
        [
            0.0,
            0.0,
            0.0,
        ]
    )
    assert waypoints_rig[1] == pytest.approx(
        [
            RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS * COS_THETA,
            RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS * SIN_THETA,
            0.0,
        ]
    )
    EXPECTED_DISTANCE = RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS * (
        RouteGenerator.NUM_WAYPOINTS - 1
    )
    assert waypoints_rig[-1] == pytest.approx(
        [COS_THETA * EXPECTED_DISTANCE, SIN_THETA * EXPECTED_DISTANCE, 0.0]
    )


def test_route_generator_start_offset(rig_waypoints_in_local):
    route_generator = RouteGeneratorRecorded(
        rig_waypoints_in_local,
        route_start_offset_m=40.0,
    )

    pose_local_to_rig = _make_pose(np.array([0.0, 0.0, 0.0]))
    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    waypoints_rig = route_rig.waypoints

    first_kept_distance = RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS * 10
    assert len(route_rig) == 10
    assert waypoints_rig[0] == pytest.approx(
        [first_kept_distance * COS_THETA, first_kept_distance * SIN_THETA, 0.0]
    )
    assert waypoints_rig[-1] == pytest.approx([80.0 * COS_THETA, 80.0 * SIN_THETA, 0.0])
    assert np.linalg.norm(waypoints_rig[1] - waypoints_rig[0]) == pytest.approx(
        RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS,
        abs=1.0e-5,
    )

    pose_local_to_rig = _make_pose(np.array([10.5 * COS_THETA, 10.5 * SIN_THETA, 0.0]))
    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    assert route_rig.waypoints[0] == pytest.approx(
        [first_kept_distance * COS_THETA, first_kept_distance * SIN_THETA, 0.0],
        abs=1.0e-4,
    )
    assert route_rig.waypoints[-1] == pytest.approx(
        [80.0 * COS_THETA, 80.0 * SIN_THETA, 0.0],
        abs=1.0e-4,
    )


def test_route_generator_nominal_along_line(rig_waypoints_in_local):
    # sanity check correct waypoints  when pose is along the line
    route_generator = RouteGeneratorRecorded(rig_waypoints_in_local)
    start_position = np.array([COS_THETA * STEP * 10.5, SIN_THETA * STEP * 10.5, 0.0])
    pose_local_to_rig = _make_pose(start_position)
    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    waypoints_rig = route_rig.waypoints

    # Use abs tolerance for float32 precision
    assert waypoints_rig[0] == pytest.approx(
        [
            0.0,
            0.0,
            0.0,
        ],
        abs=1e-5,
    )
    assert waypoints_rig[1] == pytest.approx(
        [
            RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS * COS_THETA,
            RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS * SIN_THETA,
            0.0,
        ],
        abs=1e-5,
    )
    assert np.linalg.norm(waypoints_rig[-1] - waypoints_rig[0]) == pytest.approx(
        RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS * (RouteGenerator.NUM_WAYPOINTS - 1),
        abs=1.0e-3,
    )


def test_route_generator_nominal_off_line(rig_waypoints_in_local):
    # sanity check when we are off the line
    route_generator = RouteGeneratorRecorded(rig_waypoints_in_local)

    start_position = np.array([COS_THETA * STEP * 10, SIN_THETA * STEP * 10, 0.0])
    position_with_offset = start_position + np.array([STEP, 0.0, 0.0])  # add offset
    pose_local_to_rig = _make_pose(position_with_offset)

    reference_waypoint_in_rig = np.array(
        [-STEP * (1.0 - COS_THETA**2), STEP * COS_THETA * SIN_THETA, 0.0]
    )
    expected_second_waypoint = reference_waypoint_in_rig + np.array(
        [
            COS_THETA * RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS,
            SIN_THETA * RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS,
            0.0,
        ]
    )

    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    waypoints_rig = route_rig.waypoints
    assert waypoints_rig[0] == pytest.approx(reference_waypoint_in_rig)
    assert waypoints_rig[1] == pytest.approx(expected_second_waypoint)

    assert np.linalg.norm(waypoints_rig[-1] - waypoints_rig[0]) == pytest.approx(
        RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS * (RouteGenerator.NUM_WAYPOINTS - 1),
        abs=1.0e-3,
    )


def test_route_generator_no_extrapolation(rig_waypoints_in_local):
    route_generator = RouteGeneratorRecorded(rig_waypoints_in_local)
    # sanity check truncation at the end of the route
    start_position = np.array([COS_THETA * STEP * 90, SIN_THETA * STEP * 90, 0.0])
    pose_local_to_rig = _make_pose(start_position)

    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    assert len(route_rig) == 3  # 90m, 94 m into the route, and 98 m into the route

    # check that padding works properly here
    route_rig = RouteGenerator.prepare_for_policy(route_rig)
    assert len(route_rig) == RouteGenerator.NUM_WAYPOINTS
    assert np.all(np.isnan(route_rig.waypoints[3:]))


def test_route_generator_at_end(rig_waypoints_in_local):
    route_generator = RouteGeneratorRecorded(rig_waypoints_in_local)
    # sanity check truncation at the end of the route
    pose_local_to_rig = _make_pose(rig_waypoints_in_local[-1])

    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    assert len(route_rig) == 1


def test_route_generator_passed_end(rig_waypoints_in_local):
    route_generator = RouteGeneratorRecorded(rig_waypoints_in_local)
    # last + delta in same direction as last segment
    point = 2 * rig_waypoints_in_local[-1] - rig_waypoints_in_local[-2]
    pose_local_to_rig = _make_pose(point)

    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    assert len(route_rig) == 0

    # also check that padding works properly here
    route_rig = RouteGenerator.prepare_for_policy(route_rig)
    assert len(route_rig) == RouteGenerator.NUM_WAYPOINTS
    assert np.all(np.isnan(route_rig.waypoints))


def test_route_generator_map_uses_recorded_heading_when_ego_stops():
    forward_lane = MagicMock(
        id="forward",
        center=MapPolyline(np.array([[0.0, 0.0, 0.0, 0.0], [100.0, 0.0, 0.0, 0.0]])),
        next_lanes=set(),
    )
    opposing_lane = MagicMock(
        id="opposing",
        center=MapPolyline(
            np.array([[100.0, 1.0, 0.0, math.pi], [0.0, 1.0, 0.0, math.pi]])
        ),
        next_lanes=set(),
    )
    vector_map = MagicMock()
    vector_map.get_current_lane.side_effect = lambda point, max_dist: [
        forward_lane if math.cos(point[3]) > 0.0 else opposing_lane
    ]
    vector_map.get_road_lane.side_effect = {
        forward_lane.id: forward_lane,
        opposing_lane.id: opposing_lane,
    }.__getitem__

    recorded_waypoints_in_local = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.989, 0.0, 0.0],
            [1.989, 0.0, 0.0],
        ]
    )
    recorded_quaternions_in_local = np.tile(IDENTITY_QUAT, (5, 1))

    route_generator = RouteGeneratorMap(
        recorded_waypoints_in_local,
        vector_map,
        recorded_quaternions_in_local=recorded_quaternions_in_local,
    )
    route_rig = route_generator.generate_route(
        0, _make_pose(recorded_waypoints_in_local[-1])
    )

    assert route_rig.waypoints[-1, 0] > 70.0


def test_route_generator_map(sample_artifact):  # noqa: F811
    route_generator = RouteGeneratorMap(
        sample_artifact.rig.trajectory.positions,
        sample_artifact.map,
        recorded_quaternions_in_local=sample_artifact.rig.trajectory.quaternions,
    )

    pose_local_to_rig = _make_pose(np.array([0.0, 0.0, 0.0]))
    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    waypoints_rig = route_rig.waypoints
    waypoints_local = waypoints_rig.copy()  # equivalent since we are at the origin

    # per inspection of the map
    expected_first_waypoint = np.array([0.00026, -0.0791, 0.0])
    assert waypoints_rig[0] == pytest.approx(expected_first_waypoint, abs=1.0e-2)

    # shift in the y direction
    pose_local_to_rig = Pose(
        position=pose_local_to_rig.vec3 + np.array([0.0, 1.0, 0.0], dtype=np.float32),
        quaternion=IDENTITY_QUAT,
    )
    route_rig = route_generator.generate_route(0, pose_local_to_rig)
    waypoints_rig = route_rig.waypoints
    expected_first_waypoint += np.array([0.0, -1.0, 0.0])
    assert waypoints_rig[0] == pytest.approx(expected_first_waypoint, abs=1.0e-2)

    # move along the route and check that waypoints are extended past the end of the scene
    for i in range(len(waypoints_local)):
        pose_local_to_rig = _make_pose(waypoints_local[i])
        route_rig = route_generator.generate_route(0, pose_local_to_rig)
        assert len(route_rig) == RouteGenerator.NUM_WAYPOINTS
        total_distance = route_rig.total_length
        assert total_distance == pytest.approx(
            RouteGenerator.DISTANCE_BETWEEN_WAYPOINTS
            * (RouteGenerator.NUM_WAYPOINTS - 1),
            abs=0.5,
        )


def test_find_consistent_upcoming_lane_nominal():
    upcoming_lane_ids = [["25313575", "66704058", "25313576"]] * 3
    upcoming_lane_ids.append(["66704058"])
    assert (
        RouteGeneratorMap.find_consistent_upcoming_lane_id(upcoming_lane_ids)
        == "66704058"
    )


def test_find_consistent_upcoming_lane_id_all_duplicates():
    """
    Edge case where all upcoming lane ids are the same
    """
    upcoming_lane_ids = [["25313575", "66704058", "25313576"]] * 20
    assert (
        RouteGeneratorMap.find_consistent_upcoming_lane_id(upcoming_lane_ids)
        == upcoming_lane_ids[0][0]
    )


def test_route_generator_map_sanity_off_route():
    usdz_file = "tests/data/route_generator_sanity/sanity_off_route.usdz"
    artifact = Artifact(source=usdz_file)
    # expect exception when the trajectory is far from route
    # in this case, this is because the vehicle drove off the covered map
    with pytest.raises(ValueError) as e:
        RouteGeneratorMap(
            artifact.rig.trajectory.positions,
            artifact.map,
            recorded_quaternions_in_local=artifact.rig.trajectory.quaternions,
        )
    assert "sanity check" in str(e.value)


def test_route_generator_map_sanity_fold_back():
    """
    There were some garbage maps that had next lane segments that folded back on themselves.
    This test ensures that we catch those cases.
    """

    # A portion of data from a bad map that had foldbacks
    bad_waypoints = np.array(
        [
            [2.75341370e01, -4.40550225e00, 0.00000000e00],
            [3.16241059e01, -5.39478687e00, 0.00000000e00],
            [3.56524168e01, -6.61415496e00, 0.00000000e00],
            [3.96273980e01, -8.00180967e00, 0.00000000e00],
            [4.36271219e01, -8.66692462e00, 0.00000000e00],
            [4.68018346e01, -1.09475217e01, 0.00000000e00],
            [5.06923587e01, -1.25520484e01, 0.00000000e00],
            [4.77199377e01, -1.12217031e01, 0.00000000e00],
            [4.38291105e01, -9.61351713e00, 0.00000000e00],
            [3.98998194e01, -8.10171129e00, 0.00000000e00],
        ]
    )

    with pytest.raises(ValueError):
        RouteGenerator.sanity_check_waypoints_for_foldback(bad_waypoints)


def test_route_generator_prepare_for_policy():
    """
    Test proper preparation of the polyline for the policy, including padding with NaNs
    when there are insufficient waypoints and truncation when the points aren't spaced
    properly.
    """
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.2, 0.0, 0.0],
            [8.4, 0.0, 0.0],
            [9.0, 0.0, 0.0],  # first bad one at 3rd index
            [13.2, 0.0, 0.0],
            [17.4, 0.0, 0.0],
        ]
    )
    polyline = Polyline(points=points)
    original_points = points.copy()

    result = RouteGenerator.prepare_for_policy(polyline)
    assert len(result) == RouteGenerator.NUM_WAYPOINTS
    for i in range(3):
        assert result.waypoints[i] == pytest.approx(original_points[i])
    assert np.all(np.isnan(result.waypoints[3:]))


def test_map_route_follows_lane_through_recorded_backward_motion():
    """A map route stays forward along the lane when the recorded car rolls back."""
    from trajdata.maps import VectorMap
    from trajdata.maps.vec_map_elements import RoadLane

    vector_map = VectorMap(map_id="test:straight_road")
    x = np.arange(-10.0, 101.0)
    vector_map.add_map_element(
        RoadLane(
            id="forward",
            center=MapPolyline(np.column_stack((x, np.zeros((len(x), 3))))),
        )
    )
    vector_map.lanes = list(vector_map.iter_elems())
    vector_map.compute_search_indices()
    recorded_x = np.array([0.0, 0.3, 0.7, 1.3, 1.0, 0.5, 0.8, 1.6])
    waypoints = np.column_stack((recorded_x, np.zeros((len(recorded_x), 2))))
    quaternions = np.tile([0.0, 0.0, 0.0, 1.0], (len(recorded_x), 1))

    generator = RouteGeneratorMap(
        waypoints, vector_map, recorded_quaternions_in_local=quaternions
    )
    route = generator.generate_route(0, _make_pose(np.zeros(3))).waypoints

    np.testing.assert_allclose(route[:, 1:], 0.0, atol=1e-6)
    assert np.all(np.diff(route[:, 0]) > 0.0)


def test_route_extension_that_leaves_no_points_ahead_stops_extending():
    """An extension after which no route remains ahead of the car ends the extension loop."""

    class _EndsBehindAfterExtension(RouteGeneratorRecorded):
        def _extend_waypoints(self) -> bool:
            self.route_polyline_in_local = np.column_stack(
                (np.arange(3.0), np.zeros((3, 2)))
            )
            return True

    waypoints = np.column_stack((np.arange(5.0), np.zeros((5, 2))))
    generator = _EndsBehindAfterExtension(waypoints)

    generator._ensure_sufficient_waypoints(np.array([4.0, 0.0, 0.0]))

    assert len(generator.route_polyline_in_local) == 3
