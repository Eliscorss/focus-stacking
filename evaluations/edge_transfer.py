"""Q^AB/F edge transfer metric of a fused image against its source frames; higher is better.

Measures how well the Sobel edge strength and orientation of each source survive in the
fused image, weighted by source edge strength and pooled over all frames.
"""

import math

import cv2
import numpy as np

from evaluations import sharpness

# Adjustable defaults; evaluate() keyword arguments override them.
# Initial values follow the original Q^AB/F paper, except weight_exponent (see below).
DEFAULT_PARAMETERS = {
    # Sigmoid gain of edge strength preservation, > 0; caps the strength score.
    "strength_gamma": 0.9994,
    # Sigmoid slope for edge strength, < 0 makes the score rise with preserved strength.
    # More negative: sharper transition between lost and preserved edges.
    "strength_kappa": -15.0,
    # Sigmoid midpoint for the strength ratio, in [0, 1]. Larger: stricter.
    "strength_sigma": 0.5,
    # Sigmoid gain of orientation preservation, > 0; caps the orientation score.
    "orientation_gamma": 0.9879,
    # Sigmoid slope for orientation, < 0 makes the score rise with preserved orientation.
    "orientation_kappa": -22.0,
    # Sigmoid midpoint for the orientation similarity, in [0, 1]. Larger: stricter.
    "orientation_sigma": 0.8,
    # Exponent L of the edge-strength weight g^L, >= 0; the paper's experiment used 1.5,
    # 1 is the common choice. Larger: strong edges dominate; 0: all pixels weigh equally.
    "weight_exponent": 1.0,
}


def resolve_parameters(**overrides):
    """Return the validated effective parameters."""
    unknown = set(overrides) - set(DEFAULT_PARAMETERS)
    if unknown:
        raise ValueError(f"Unknown Q^AB/F parameters: {', '.join(sorted(unknown))}")
    parameters = {**DEFAULT_PARAMETERS, **overrides}
    for key, value in parameters.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value)):
            raise ValueError(f"{key} must be a finite number.")
        parameters[key] = float(value)
    for key in ("strength_gamma", "orientation_gamma"):
        if parameters[key] <= 0:
            raise ValueError(f"{key} must be > 0.")
    for key in ("strength_sigma", "orientation_sigma"):
        if not 0 <= parameters[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1].")
    if parameters["weight_exponent"] < 0:
        raise ValueError("weight_exponent must be >= 0.")
    return parameters


def _edges(gray, region):
    """Return Sobel edge strength and orientation in (-pi/2, pi/2] inside the ROI."""
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)[region]
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)[region]
    strength = cv2.magnitude(sx, sy)
    # A vertical gradient (sx = 0) has orientation pi/2; its sign does not matter below.
    ratio = np.divide(sy, sx, out=np.full_like(sy, np.inf), where=sx != 0)
    return strength, np.arctan(ratio)


def _sigmoid(value, gamma, kappa, sigma):
    """Return gamma / (1 + exp(kappa * (value - sigma)))."""
    return gamma / (1.0 + np.exp(kappa * (value - sigma)))


def evaluate(fused, gray_images, *, roi=None, **overrides):
    """Return the Q^AB/F score of a fused BGR image as a dict.

    gray_images are the float32 [0, 1] grayscale copies of the aligned sources.
    """
    p = resolve_parameters(**overrides)
    fused_gray, region, sources = sharpness._prepare_sources(fused, gray_images, roi)
    fused_strength, fused_angle = _edges(fused_gray, region)
    numerator = denominator = 0.0
    for gray in sources:
        strength, angle = _edges(gray, region)
        # Relative strength: smaller over larger; equal (1) where both are zero.
        larger = np.maximum(strength, fused_strength)
        relative = np.divide(np.minimum(strength, fused_strength), larger,
                             out=np.ones_like(larger), where=larger > 0)
        # Orientation similarity modulo pi, so inverted contrast still counts as preserved.
        orientation = np.abs(np.abs(angle - fused_angle) - np.pi / 2) / (np.pi / 2)
        preserved = (_sigmoid(relative, p["strength_gamma"], p["strength_kappa"],
                              p["strength_sigma"])
                     * _sigmoid(orientation, p["orientation_gamma"], p["orientation_kappa"],
                                p["orientation_sigma"]))
        weight = strength ** p["weight_exponent"]
        numerator += float(np.sum(preserved * weight, dtype=np.float64))
        denominator += float(np.sum(weight, dtype=np.float64))
    if denominator <= 0:
        raise ValueError("Q^AB/F is undefined: the source frames have no edges in the ROI.")
    return {"q_abf": numerator / denominator}
