# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from types import MappingProxyType
from typing import Final

OBSTACLE_CLASS_NAME_TO_ID: Final = MappingProxyType(
    {
        "car": 0,
        "truck": 1,
        "pedestrian": 2,
        "cyclist": 3,
        "others": 4,
    }
)
OBSTACLE_CLASS_ID_TO_NAME: Final = MappingProxyType(
    {class_id: name for name, class_id in OBSTACLE_CLASS_NAME_TO_ID.items()}
)


def obstacle_class_metadata() -> dict:
    return {
        "obstacle_class_name_2_id": dict(OBSTACLE_CLASS_NAME_TO_ID),
        "obstacle_class_id_2_name": dict(OBSTACLE_CLASS_ID_TO_NAME),
    }


def obstacle_class_id_from_label(label: str) -> int:
    """Map a raw ``label_class`` string onto an ``OBSTACLE_CLASS_NAME_TO_ID`` id.

    Matching is by exact class name first, then by a set of known synonyms per class.
    Anything unrecognised falls through to ``others``, which CATK sees as
    ``AGENT_TYPE_OTHER``; ``token_processor`` builds no token table for that type, so
    such an agent ends up with an all-zero table and cannot move. Prefer extending the
    synonym sets here over letting a new label reach the fallback.
    """
    normalized = str(label).lower()
    class_name_to_id = OBSTACLE_CLASS_NAME_TO_ID
    if normalized in class_name_to_id:
        return class_name_to_id[normalized]
    if normalized in {"automobile", "vehicle", "car"}:
        return class_name_to_id["car"]
    if normalized in {"person", "pedestrian"} or normalized.startswith("person"):
        return class_name_to_id["pedestrian"]
    if normalized in {
        "bicycle",
        "bike",
        "cyclist",
        "cycle",
        "rider",
    } or normalized.startswith("cycle"):
        return class_name_to_id["cyclist"]
    if normalized in {"truck", "bus", "trailer", "other_vehicle", "heavy_truck"}:
        return class_name_to_id["truck"]
    return class_name_to_id["others"]
