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
    "A continuous photorealistic driving shot on a city street. The camera starts facing "
    "forward, rises smoothly and pulls back to reveal a black sedan. From an elevated angle "
    "the camera makes one full orbit around the moving sedan, pausing at each quarter turn "
    "and returning to the rear view. Consistent black bodywork, windows, roof and wheels. The "
    "sedan follows its lane. Continuous detailed asphalt, natural contact shadows and "
    "coherent lane markings across the entire road surface, including the pavement beneath "
    "and around the car. Preserve the surrounding traffic, buildings, trees and daylight. "
    "Smooth camera motion and stable geometry throughout."
)
