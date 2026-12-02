"""Q_Y structural similarity metric of a fused image against its source frames; higher is better.

In each local window, uses the variance-weighted SSIM to all sources where the sources are
mutually similar, and the best SSIM to any source where they differ.
"""

import math

import cv2
import numpy as np

from evaluations import sharpness

# Adjustable defaults; evaluate() keyword arguments override them.
# Initial values follow the original Q_Y paper; the window shape follows its common
# reference implementation, since the paper gives only the size.
DEFAULT_PARAMETERS = {
    # Gaussian window size, px, odd >= 3. Larger: smoother maps, less local detail.
    "window_size": 7,
    # Gaussian window standard deviation, px, > 0. Larger: flatter weighting in the window.
    "window_sigma": 1.5,
    # SSIM stabilizing constants on [0, 1] intensities, > 0. Near zero as in the paper;
    # larger values damp SSIM in flat, noisy windows but bias it towards 1 there.
    "c1": 2e-16,
    "c2": 2e-16,
    # Least pairwise source SSIM, in [-1, 1], for a window to count as redundant.
    # Larger: more windows use the best-source rule instead of the weighted mean.
    "similarity_threshold": 0.75,
}


def resolve_parameters(**overrides):
    """Return the validated effective parameters."""
    unknown = set(overrides) - set(DEFAULT_PARAMETERS)
    if unknown:
        raise ValueError(f"Unknown Q_Y parameters: {', '.join(sorted(unknown))}")
    parameters = {**DEFAULT_PARAMETERS, **overrides}
    size = parameters["window_size"]
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 3 or size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3.")
    parameters["window_size"] = int(size)
    for key in ("window_sigma", "c1", "c2", "similarity_threshold"):
        value = parameters[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value)):
            raise ValueError(f"{key} must be a finite number.")
        parameters[key] = float(value)
    for key in ("window_sigma", "c1", "c2"):
        if parameters[key] <= 0:
            raise ValueError(f"{key} must be > 0.")
    if not -1 <= parameters["similarity_threshold"] <= 1:
        raise ValueError("similarity_threshold must be in [-1, 1].")
    return parameters


def _ssim(mean_a, var_a, mean_b, var_b, covariance, c1, c2):
    """Return the SSIM map from local means, variances and covariance."""
    return (((2 * mean_a * mean_b + c1) * (2 * covariance + c2))
            / ((mean_a ** 2 + mean_b ** 2 + c1) * (var_a + var_b + c2)))


def evaluate(fused, gray_images, *, roi=None, **overrides):
    """Return the Q_Y score of a fused BGR image as a dict.

    gray_images are the float32 [0, 1] grayscale copies of the aligned sources.
    """
    p = resolve_parameters(**overrides)
    fused_gray, region, sources = sharpness._prepare_sources(fused, gray_images, roi)
    # Filter a crop with a half-window margin: identical to filtering the full image
    # inside the ROI, with far less memory.
    radius = p["window_size"] // 2
    height, width = fused_gray.shape
    rows, columns = region
    y0, y1 = max(rows.start - radius, 0), min(rows.stop + radius, height)
    x0, x1 = max(columns.start - radius, 0), min(columns.stop + radius, width)
    inner = (slice(rows.start - y0, rows.stop - y0), slice(columns.start - x0, columns.stop - x0))
    size = (p["window_size"], p["window_size"])
    c1, c2 = p["c1"], p["c2"]

    def blur(image):
        return cv2.GaussianBlur(image, size, p["window_sigma"],
                                borderType=cv2.BORDER_REFLECT_101)

    def crop(gray):
        return gray[y0:y1, x0:x1].astype(np.float64)

    f = crop(fused_gray)
    mean_f = blur(f)
    var_f = np.maximum(blur(f * f) - mean_f ** 2, 0)
    means, variances = [], []
    for gray in sources:
        image = crop(gray)
        mean = blur(image)
        means.append(mean)
        variances.append(np.maximum(blur(image * image) - mean ** 2, 0))

    # Least SSIM over all source pairs; a single source is trivially redundant.
    least = np.full(f.shape, np.inf)
    for i in range(len(sources)):
        image = crop(sources[i])
        for j in range(i + 1, len(sources)):
            covariance = blur(image * crop(sources[j])) - means[i] * means[j]
            np.minimum(least, _ssim(means[i], variances[i], means[j], variances[j],
                                    covariance, c1, c2), out=least)

    total_variance = sum(variances)
    weighted = np.zeros_like(f)
    best = np.full(f.shape, -np.inf)
    for gray, mean, variance in zip(sources, means, variances):
        covariance = blur(crop(gray) * f) - mean * mean_f
        similarity = _ssim(mean, variance, mean_f, var_f, covariance, c1, c2)
        # Equal weights where every source window is flat.
        weight = np.divide(variance, total_variance,
                           out=np.full_like(variance, 1.0 / len(sources)),
                           where=total_variance > 0)
        weighted += weight * similarity
        np.maximum(best, similarity, out=best)
    quality = np.where(least >= p["similarity_threshold"], weighted, best)
    return {"q_y": float(np.mean(quality[inner], dtype=np.float64))}
