"""GFDF guided-filter multi-focus fusion.

A guided-filter-refined focus map selects one frame per pixel, and guided-filter
weight maps blend the frames across focus boundaries.
"""

import math

import cv2
import numpy as np


# Adjustable defaults; stack() keyword arguments override them.
# Initial values follow the GFDF paper.
DEFAULT_PARAMETERS = {
    # Mean-filter window for the rough focus map, px, odd >= 1 (5-15 works).
    # Larger: coarser structure; smaller: follows texture and noise.
    "mean_window": 7,
    # Guided-filter radius r for refining the focus map, px (window 2r+1), >= 1.
    # Larger: smoother focus map; smaller: closer to the rough map.
    "focus_radius": 5,
    # Guided-filter eps for the focus map, variance of [0, 1] gray, > 0.
    # Larger: closer to a box mean; smaller: follows edges more closely.
    "focus_eps": 0.3,
    # Regions below this fraction of the image area are relabeled, 0 <= R < 1; 0 disables.
    # Larger: fewer noisy islands but may erase narrow in-focus bands.
    "small_region_ratio": 0.01,
    # Guided-filter radius for the final weight maps, px, >= 1.
    # Larger: wider blending at focus boundaries; smaller: harder transitions.
    "weight_radius": 5,
    # Guided-filter eps for the final weight maps, same scale as focus_eps, > 0.
    # Larger: smoother weights; smaller: follows edges of the fused guide.
    "weight_eps": 0.3,
}

# Round scores so floating-point noise cannot break exact ties (e.g. flat regions).
_SCORE_DECIMALS = 12


def _positive_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _positive_float(name, value):
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a finite number greater than 0.")
    return float(value)


def resolve_parameters(shape, **overrides):
    """Return the validated effective parameters for an image of the given shape."""
    unknown = sorted(set(overrides) - set(DEFAULT_PARAMETERS))
    if unknown:
        raise TypeError(f"Unknown guided filter parameters: {', '.join(unknown)}")
    values = {**DEFAULT_PARAMETERS, **overrides}

    mean_window = _positive_int("mean_window", values["mean_window"])
    if mean_window % 2 == 0:
        raise ValueError("mean_window must be a positive odd integer.")
    ratio = values["small_region_ratio"]
    if (not isinstance(ratio, (int, float)) or isinstance(ratio, bool)
            or not math.isfinite(ratio) or not 0 <= ratio < 1):
        raise ValueError("small_region_ratio must be at least 0 and below 1.")
    height, width = shape[:2]
    if height < 1 or width < 1:
        raise ValueError("The image must not be empty.")
    return {"mean_window": mean_window,
            "focus_radius": _positive_int("focus_radius", values["focus_radius"]),
            "focus_eps": _positive_float("focus_eps", values["focus_eps"]),
            "small_region_ratio": float(ratio),
            "weight_radius": _positive_int("weight_radius", values["weight_radius"]),
            "weight_eps": _positive_float("weight_eps", values["weight_eps"]),
            "min_area_pixels": math.ceil(ratio * height * width)}


def guided_filter(guide, src, radius, eps):
    """Return src filtered by the guided filter with a grayscale guide, as float64."""
    guide = np.asarray(guide, dtype=np.float64)
    src = np.asarray(src, dtype=np.float64)
    size = (2 * radius + 1, 2 * radius + 1)
    # Divide box sums by in-image pixel counts, so borders need no padding.
    counts = cv2.boxFilter(np.ones(guide.shape), -1, size, normalize=False,
                           borderType=cv2.BORDER_CONSTANT)

    def mean(values):
        return cv2.boxFilter(values, -1, size, normalize=False,
                             borderType=cv2.BORDER_CONSTANT) / counts

    mean_guide, mean_src = mean(guide), mean(src)
    a = ((mean(guide * src) - mean_guide * mean_src)
         / (mean(guide * guide) - mean_guide * mean_guide + eps))
    b = mean_src - a * mean_guide
    return mean(a) * guide + mean(b)


def focus_map(gray, parameters):
    """Return the guided-filter-refined focus score of a grayscale image."""
    gray = gray.astype(np.float64)
    window = parameters["mean_window"]
    rough = np.abs(gray - cv2.blur(gray, (window, window), borderType=cv2.BORDER_REPLICATE))
    refined = guided_filter(gray, rough, parameters["focus_radius"], parameters["focus_eps"])
    return np.round(refined, _SCORE_DECIMALS)


def remove_small_regions(labels, count, min_area):
    """Return a copy of labels where regions below min_area take the most common neighbor label."""
    labels = labels.copy()
    if min_area <= 1:
        return labels
    height, width = labels.shape
    ring_kernel = np.ones((3, 3), dtype=np.uint8)
    for label in range(count):
        mask = (labels == label).astype(np.uint8)
        components, regions, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for region in range(1, components):
            x, y, w, h, area = stats[region]
            if area >= min_area:
                continue
            # The ring lies within the bounding box grown by one pixel.
            y0, y1 = max(y - 1, 0), min(y + h + 1, height)
            x0, x1 = max(x - 1, 0), min(x + w + 1, width)
            inside = regions[y0:y1, x0:x1] == region
            ring = cv2.dilate(inside.astype(np.uint8), ring_kernel).astype(bool) & ~inside
            neighbors = labels[y0:y1, x0:x1][ring]
            # Only a region covering the whole image has no ring.
            if neighbors.size:
                labels[y0:y1, x0:x1][inside] = np.bincount(neighbors, minlength=count).argmax()
    return labels


def stack(images, *, gray_images=None, **overrides):
    """Fuse aligned uint8/uint16 BGR images into one image of the same shape and dtype."""
    if len(images) == 0:
        raise ValueError("At least one color image is required.")
    first = images[0]
    if not isinstance(first, np.ndarray) or first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("Images must be three-channel BGR arrays.")
    if first.dtype not in (np.uint8, np.uint16):
        raise ValueError("Color images must use uint8 or uint16 pixels.")
    for image in images:
        if image.shape != first.shape or image.dtype != first.dtype:
            raise ValueError("All color images must have the same shape and dtype.")
    if gray_images is not None and len(gray_images) != len(images):
        raise ValueError("Each color image must have a corresponding grayscale image.")
    parameters = resolve_parameters(first.shape, **overrides)
    pixel_max = float(np.iinfo(first.dtype).max)

    def gray_of(index):
        gray = (cv2.cvtColor(images[index].astype(np.float32) / pixel_max, cv2.COLOR_BGR2GRAY)
                if gray_images is None else gray_images[index])
        if (gray.shape != first.shape[:2] or gray.dtype != np.float32
                or not np.isfinite(gray).all() or gray.min() < 0 or gray.max() > 1):
            raise ValueError("Grayscale copies must be finite float32 arrays in [0, 1].")
        return gray

    # Label each pixel with the frame of highest focus score.
    best_score, labels = None, np.zeros(first.shape[:2], dtype=np.int32)
    for index in range(len(images)):
        score = focus_map(gray_of(index), parameters)
        if index == 0:
            best_score = score
            continue
        # Strict comparison keeps the earlier frame on ties.
        replace = score > best_score
        best_score[replace] = score[replace]
        labels[replace] = index
    del best_score
    labels = remove_small_regions(labels, len(images), parameters["min_area_pixels"])

    # Initial fused grayscale image, used as the guide for the weight maps.
    present = np.flatnonzero(np.bincount(labels.ravel(), minlength=len(images)))
    fused_gray = np.zeros(first.shape[:2], dtype=np.float64)
    for index in present:
        selected = labels == index
        fused_gray[selected] = gray_of(index)[selected]

    # Blend with one guided-filtered weight map per frame present in the labels.
    numerator = np.zeros(first.shape, dtype=np.float64)
    denominator = np.zeros(first.shape[:2], dtype=np.float64)
    for index in present:
        weight = np.maximum(guided_filter(fused_gray, labels == index,
                                          parameters["weight_radius"],
                                          parameters["weight_eps"]), 0)
        numerator += weight[..., None] * images[index]
        denominator += weight
    # The unclipped weights sum to 1, so clipped sums are at least 1 up to rounding.
    if not np.isfinite(denominator).all() or denominator.min() <= 0:
        raise RuntimeError("Fusion weights do not have a finite positive sum.")
    result = numerator / denominator[..., None]
    return np.rint(np.clip(result, 0, pixel_max)).astype(first.dtype)
