# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The candidate label cushion flags near misses of the road edge."""

from types import SimpleNamespace

import numpy as np
import shapely
from trajdata.maps import vec_map_elements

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
        possible_lanes=[], current_lanes_containing_polygon=[], lane_union=None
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
