"""Box geometry adapted from drivestudio (MIT)."""
import numpy as np


def get_corners(length: float, width: float, height: float):
    """Return the eight corners of an origin-centered box as a 3 × 8 array."""
    x, y, z = length / 2, width / 2, height / 2
    return np.array([
        [-x, -x, x, x, -x, -x, x, x],
        [y, -y, -y, y, y, -y, -y, y],
        [z, z, z, z, -z, -z, -z, -z],
    ])
