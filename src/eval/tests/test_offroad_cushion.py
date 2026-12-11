# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The plan label cushion flags near misses of the road edge."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from trajdata.maps import vec_map_elements

from eval.scenario_rules.regions import Region
from eval.scorers.offroad import _is_offroad


def _map_with_edge_at_y(y: float):
    road_edge = SimpleNamespace(
        polyline=SimpleNamespace(points=np.array([[-10.0, y, 0.0], [10.0, y, 0.0]]))
    )
    return SimpleNamespace(
        search_kdtrees={vec_map_elements.MapElementType.ROAD_EDGE: object()},
        get_road_edges_within=lambda *_args, **_kwargs: [road_edge],
    )


def test_cushion_flags_a_footprint_that_stays_short_of_the_edge() -> None:
    # Footprint 4 m x 2 m centred on the origin; the road edge runs along y = 1.2, so the
    # footprint stops 0.2 m short of it: on-road for the touch test, off-road inside a 0.3 m cushion.
    ego_polygon = shapely.box(-2.0, -1.0, 2.0, 1.0)
    common = dict(
        possible_lanes=[],
        current_lanes_containing_polygon=[],
        lane_union=None,
        timestamp_us=0,
        elevation_tolerance_m=2.0,
    )
    ego_xyzh = np.array([0.0, 0.0, 0.0, 0.0])

    assert (
        _is_offroad(_map_with_edge_at_y(1.2), ego_xyzh, ego_polygon, **common) is False
    )
    assert (
        _is_offroad(
            _map_with_edge_at_y(1.2), ego_xyzh, ego_polygon, cushion_m=0.3, **common
        )
        is True
    )
    # 0.5 m short of the edge clears a 0.3 m cushion.
    assert (
        _is_offroad(
            _map_with_edge_at_y(1.5), ego_xyzh, ego_polygon, cushion_m=0.3, **common
        )
        is False
    )


@pytest.mark.parametrize(
    ("timestamp", "elevation", "width", "cushion", "offroad"),
    [
        (10, 0, 1, 0, False),
        (20, 0, 1, 0, True),
        (10, 2.5, 1, 0, True),
        (10, 0, 1.1, 0, True),
        (10, 0, 1, 0.1, True),
    ],
)
def test_drivable_area_extends_lane_across_edge(
    timestamp, elevation, width, cushion, offroad
):
    lane = shapely.box(-10, -3, 10, 0)
    area = Region(
        "passage",
        "drivable_area",
        [[-5, 0], [5, 0], [5, 1], [-5, 1]],
        0,
        "test",
        start_us=10,
        end_us=20,
    )
    verdict = _is_offroad(
        _map_with_edge_at_y(0),
        np.array([0, 0, elevation, 0]),
        shapely.box(-2, -1, 2, width),
        possible_lanes=[object()],
        current_lanes_containing_polygon=[],
        lane_union=lane,
        cushion_m=cushion,
        drivable_areas=[area],
        timestamp_us=timestamp,
        elevation_tolerance_m=2,
    )
    assert verdict is offroad
