"""Gradient overshoot ratio of a fused image; lower is better.

Counts pixels whose fused Sobel edge strength exceeds that of every source frame,
which marks seams, halos, ringing and amplified noise.
"""

import math

import cv2
import numpy as np

from evaluations import sharpness

# Adjustable defaults; evaluate() keyword arguments override them.
# Initial values are engineering choices.
DEFAULT_PARAMETERS = {
    # Relative margin k over the strongest source edge strength, dimensionless, >= 0.
    # Larger: ignores milder sharpening; smaller: flags rounding noise.
    "overshoot_factor": 0.1,
    # Absolute margin added to the limit, Sobel magnitude on [0, 1] gray (full step = 4),
    # >= 0; 0.02 is about 1-2 8-bit levels. Larger: ignores weak overshoot in flat areas.
    "overshoot_floor": 0.02,
    # Max-filter window on the per-pixel source maximum, px, odd >= 1; 1 disables.
    # 3 tolerates ~1 px misalignment. Larger: tolerates more, may hide seams.
    "source_max_window": 3,
}


def resolve_parameters(**overrides):
    """Return the validated effective parameters."""
    unknown = set(overrides) - set(DEFAULT_PARAMETERS)
    if unknown:
        raise ValueError(f"Unknown gradient overshoot parameters: {', '.join(sorted(unknown))}")
    parameters = {**DEFAULT_PARAMETERS, **overrides}
    for key in ("overshoot_factor", "overshoot_floor"):
        value = parameters[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"{key} must be a finite number >= 0.")
        parameters[key] = float(value)
    window = parameters["source_max_window"]
    if (isinstance(window, bool) or not isinstance(window, (int, np.integer))
            or window < 1 or window % 2 == 0):
        raise ValueError("source_max_window must be a positive odd integer.")
    parameters["source_max_window"] = int(window)
    return parameters


def _edge_strength(gray):
    """Return the 3 x 3 Sobel gradient magnitude of a grayscale image."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    return cv2.magnitude(gx, gy)


def evaluate(fused, gray_images, *, roi=None, **overrides):
    """Return the gradient overshoot ratio of a fused BGR image as a dict.

    gray_images are the float32 [0, 1] grayscale copies of the aligned sources.
    """
    parameters = resolve_parameters(**overrides)
    # Same grayscale and region as Tenengrad.
    fused_gray, region = sharpness._prepare(fused, roi)
    if not gray_images:
        raise ValueError("Gradient overshoot needs at least one source grayscale image.")
    source_max = None
    for gray in gray_images:
        if (not isinstance(gray, np.ndarray) or gray.dtype != np.float32
                or gray.shape != fused_gray.shape):
            raise ValueError("Source grayscale copies must be float32 arrays matching the fused image.")
        if not np.isfinite(gray).all() or gray.min() < 0 or gray.max() > 1:
            raise ValueError("Source grayscale copies must be finite and in [0, 1].")
        strength = _edge_strength(gray)
        if source_max is None:
            source_max = strength
        else:
            np.maximum(source_max, strength, out=source_max)
    window = parameters["source_max_window"]
    if window > 1:
        source_max = cv2.dilate(source_max, np.ones((window, window), np.uint8))
    limit = (1.0 + parameters["overshoot_factor"]) * source_max[region] + parameters["overshoot_floor"]
    overshoot = _edge_strength(fused_gray)[region] > limit
    return {"gradient_overshoot_ratio": float(np.mean(overshoot, dtype=np.float64))}
