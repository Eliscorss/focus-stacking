"""Laplacian pyramid multi-focus fusion.

Detail levels take the coefficient with the highest local energy; the top level
averages the frames with the highest local deviation and entropy.
"""

import math

import cv2
import numpy as np


# Adjustable defaults; stack() keyword arguments override them.
DEFAULT_PARAMETERS = {
    # Requested number of pyramid reductions, >= 0; capped so the top level keeps
    # min_top_size px per side. More: handles wider blur, coarser top level.
    "levels": 5,
    # Smallest allowed top-level side, px, >= 1 and >= both windows below; a safety limit.
    # Larger: fewer effective levels on small images.
    "min_top_size": 8,
    # Weights for detail-level region energy: odd square, non-negative, normalized
    # before use (see binomial_weights/box_weights).
    # Larger: steadier decisions but wider halos; smaller: follows noise more.
    "energy_weights": ((1, 4, 6, 4, 1), (4, 16, 24, 16, 4), (6, 24, 36, 24, 6),
                       (4, 16, 24, 16, 4), (1, 4, 6, 4, 1)),
    # Window for top-level local deviation and entropy, top-level px, odd >= 1.
    # Larger: steadier statistics but coarser decisions.
    "top_window": 3,
    # Gray levels for top-level local entropy, >= 2; 256 matches 8-bit gray.
    # Fewer: ignores small brightness differences, more ties.
    "entropy_bins": 256,
}

# Round scores so floating-point noise cannot break exact ties (e.g. flat regions).
_SCORE_DECIMALS = 12


def _odd_window(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1 or value % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer.")
    return value


def binomial_weights(size):
    """Return an odd size x size binomial weight matrix."""
    _odd_window("Energy window size", size)
    row = [math.comb(size - 1, k) for k in range(size)]
    return tuple(tuple(a * b for b in row) for a in row)


def box_weights(size):
    """Return an odd size x size matrix of ones."""
    _odd_window("Energy window size", size)
    return ((1,) * size,) * size


def resolve_parameters(shape, **overrides):
    """Return the validated effective parameters, with levels capped for this image shape."""
    unknown = sorted(set(overrides) - set(DEFAULT_PARAMETERS))
    if unknown:
        raise TypeError(f"Unknown Laplacian pyramid parameters: {', '.join(unknown)}")
    values = {**DEFAULT_PARAMETERS, **overrides}

    requested = values["levels"]
    if not isinstance(requested, int) or isinstance(requested, bool) or requested < 0:
        raise ValueError("levels must be a non-negative integer.")
    min_top_size = values["min_top_size"]
    if not isinstance(min_top_size, int) or isinstance(min_top_size, bool) or min_top_size < 1:
        raise ValueError("min_top_size must be a positive integer.")
    weights = np.asarray(values["energy_weights"], dtype=np.float64)
    if (weights.ndim != 2 or weights.shape[0] != weights.shape[1] or weights.shape[0] % 2 == 0
            or not np.isfinite(weights).all() or weights.min() < 0 or weights.sum() <= 0):
        raise ValueError("energy_weights must be an odd square, finite, non-negative "
                         "matrix with a positive sum.")
    top_window = _odd_window("top_window", values["top_window"])
    bins = values["entropy_bins"]
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
        raise ValueError("entropy_bins must be an integer of at least 2.")
    if max(weights.shape[0], top_window) > min_top_size:
        raise ValueError("min_top_size must be at least as large as both windows.")

    height, width = shape[:2]
    if min(height, width) < min_top_size:
        raise ValueError(f"The image must be at least {min_top_size} pixels per side.")
    levels = 0
    # pyrDown rounds odd sizes up, so every level is computed exactly as built.
    while levels < requested and min((height + 1) // 2, (width + 1) // 2) >= min_top_size:
        height, width = (height + 1) // 2, (width + 1) // 2
        levels += 1
    return {"requested_levels": requested, "levels": levels, "top_size_hw": [height, width],
            "min_top_size": min_top_size, "energy_weights": weights.tolist(),
            "top_window": top_window, "entropy_bins": bins}


def build_pyramid(image, levels):
    """Return float32 pyramid levels: detail levels first, Gaussian top level last."""
    current = image.astype(np.float32)
    pyramid = []
    for _ in range(levels):
        smaller = cv2.pyrDown(current, borderType=cv2.BORDER_REFLECT_101)
        # dstsize restores odd sizes; pyrUp supports only the reflect-101 border.
        expanded = cv2.pyrUp(smaller, dstsize=(current.shape[1], current.shape[0]))
        pyramid.append(current - expanded)
        current = smaller
    pyramid.append(current)
    return pyramid


def reconstruct(pyramid):
    """Return the image rebuilt from a pyramid made by build_pyramid."""
    current = pyramid[-1]
    for level in reversed(pyramid[:-1]):
        current = level + cv2.pyrUp(current, dstsize=(level.shape[1], level.shape[0]))
    return current


def region_energy(level, weights):
    """Return the weighted local sum of squared coefficients."""
    energy = cv2.filter2D(np.square(level, dtype=np.float64), cv2.CV_64F, weights,
                          borderType=cv2.BORDER_REFLECT_101)
    return np.round(energy, _SCORE_DECIMALS)


def local_deviation(top, window):
    """Return the local gray-level variance over a window."""
    values = top.astype(np.float64)
    mean = cv2.boxFilter(values, -1, (window, window), normalize=True,
                         borderType=cv2.BORDER_REFLECT_101)
    mean_square = cv2.boxFilter(values * values, -1, (window, window), normalize=True,
                                borderType=cv2.BORDER_REFLECT_101)
    return np.round(np.maximum(mean_square - mean * mean, 0), _SCORE_DECIMALS)


def local_entropy(top, window, bins):
    """Return the local gray-level entropy in bits over a window."""
    levels = np.clip(np.floor(top.astype(np.float64) * bins), 0, bins - 1).astype(np.int32)
    entropy = np.zeros(top.shape, dtype=np.float64)
    for value in np.unique(levels):
        probability = cv2.boxFilter((levels == value).astype(np.float64), -1, (window, window),
                                    normalize=True, borderType=cv2.BORDER_REFLECT_101)
        present = probability > 0
        entropy[present] -= probability[present] * np.log2(probability[present])
    return np.round(entropy, _SCORE_DECIMALS)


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
    levels = parameters["levels"]
    weights = np.asarray(parameters["energy_weights"], dtype=np.float64)
    weights /= weights.sum()
    window, bins = parameters["top_window"], parameters["entropy_bins"]
    pixel_max = float(np.iinfo(first.dtype).max)

    # Keep only running winners per level instead of every frame's pyramid.
    best_energy, fused = [None] * levels, [None] * (levels + 1)
    best_deviation = best_entropy = deviation_top = entropy_top = None
    for index, image in enumerate(images):
        gray = (cv2.cvtColor(image.astype(np.float32) / pixel_max, cv2.COLOR_BGR2GRAY)
                if gray_images is None else gray_images[index])
        if (gray.shape != first.shape[:2] or gray.dtype != np.float32
                or not np.isfinite(gray).all() or gray.min() < 0 or gray.max() > 1):
            raise ValueError("Grayscale copies must be finite float32 arrays in [0, 1].")
        # Grayscale pyramids decide; color pyramids supply all three channels.
        gray_pyramid = build_pyramid(gray, levels)
        color_pyramid = build_pyramid(image, levels)

        for level in range(levels):
            energy = region_energy(gray_pyramid[level], weights)
            if index == 0:
                best_energy[level], fused[level] = energy, color_pyramid[level]
                continue
            # Strict comparison keeps the earlier frame on ties.
            replace = energy > best_energy[level]
            best_energy[level][replace] = energy[replace]
            fused[level][replace] = color_pyramid[level][replace]

        deviation = local_deviation(gray_pyramid[levels], window)
        entropy = local_entropy(gray_pyramid[levels], window, bins)
        top = color_pyramid[levels]
        if index == 0:
            best_deviation, deviation_top = deviation, top
            best_entropy, entropy_top = entropy, top.copy()
        else:
            replace = deviation > best_deviation
            best_deviation[replace] = deviation[replace]
            deviation_top[replace] = top[replace]
            replace = entropy > best_entropy
            best_entropy[replace] = entropy[replace]
            entropy_top[replace] = top[replace]
        del gray_pyramid, color_pyramid

    # Top level: average of the deviation and entropy winners.
    fused[levels] = (deviation_top + entropy_top) / 2
    result = reconstruct(fused)
    return np.rint(np.clip(result, 0, pixel_max)).astype(first.dtype)
