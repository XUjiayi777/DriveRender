"""Conservative outlier rejection on the calibrated depth grid."""

import numpy as np

from .alignment import edges


def supported_depth(z, valid):
    """Keep a point with nearby depth support, including along thin branches."""
    # Opposite neighbors protect one-pixel-wide structures. The vote test
    # rejects tiny isolated patches that survive the 3x3 discontinuity test.
    pad = np.pad(np.where(valid, z, 0), 1)
    h, w = z.shape
    tolerance = np.maximum(0.08, 0.045 * z)
    votes = np.zeros_like(z, np.uint8)
    line = np.zeros_like(valid)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        pair = []
        for sign in (-1, 1):
            x, y = 1 + dx * sign, 1 + dy * sign
            other = pad[y : y + h, x : x + w]
            close = (other > 0) & (np.abs(other - z) < tolerance)
            votes += close
            pair.append(close)
        line |= pair[0] & pair[1]
    return (votes >= 4) | line


def point_mask(data, *, filter_flying_points):
    """Filter depth edges and isolated static points after confidence gating."""
    valid = data["valid"]
    reject = edges(data["depth"], valid)
    if not filter_flying_points:
        return valid & ~reject

    for c, edge in enumerate(reject):
        z = data["depth"][c]
        keep = valid[c] & ~edge
        static = keep & ~data["moving"][c]
        unsupported = static & ~supported_depth(z, keep)
        if data["stats"]:
            data["stats"][c].update(
                depth_edges=int(edge.sum()),
                unsupported=int(unsupported.sum()),
                retained=int((keep & ~unsupported).sum()),
            )
        reject[c] |= unsupported
    return valid & ~reject
