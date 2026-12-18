"""Prepare orbit and follow cameras for DriveRender."""

from .config import (
    CASE_TYPES,
    COUNT,
    HERE,
    add_options,
    configuration,
    depth_root,
    frame_count,
    ground_height,
    history_limit,
    hole_filter,
    input_root,
    mode,
    valid_scene_id,
)

__all__ = [
    "CASE_TYPES",
    "COUNT",
    "HERE",
    "PROMPT",
    "add_options",
    "configuration",
    "depth_root",
    "frame_count",
    "ground_height",
    "history_limit",
    "hole_filter",
    "input_root",
    "mode",
    "valid_scene_id",
]

PROMPT = (
    "A photorealistic shot of a black sedan driving along a road. "
    "The camera moves smoothly while the car and surroundings remain visually consistent."
)
