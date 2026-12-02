"""Q_NCIE nonlinear correlation information entropy of a fused image and its sources; higher is better.

Builds the matrix of rank-based nonlinear correlation coefficients between all source frames
and the fused image, and turns its eigenvalue spread into a [0, 1] correlation score.
"""

import numpy as np

from evaluations import sharpness

# Adjustable defaults; evaluate() keyword arguments override them.
# The bin count follows common image fusion practice (8-bit gray levels).
DEFAULT_PARAMETERS = {
    # Number b of equal-count rank bins per image, integer >= 2. Larger: finer
    # dependence, but fewer pixels per joint bin and a higher small-sample bias.
    "bins": 256,
}


def resolve_parameters(**overrides):
    """Return the validated effective parameters."""
    unknown = set(overrides) - set(DEFAULT_PARAMETERS)
    if unknown:
        raise ValueError(f"Unknown Q_NCIE parameters: {', '.join(sorted(unknown))}")
    parameters = {**DEFAULT_PARAMETERS, **overrides}
    bins = parameters["bins"]
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer >= 2.")
    parameters["bins"] = int(bins)
    return parameters


def _rank_bins(values, bins):
    """Return equal-count rank bins of values; ties keep their pixel order."""
    labels = np.empty(values.size, dtype=np.int64)
    labels[np.argsort(values, kind="stable")] = np.arange(values.size) * bins // values.size
    return labels


def _entropy(counts, total, bins):
    """Return the entropy with logarithm base bins of a count histogram."""
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log(p)) / np.log(bins))


def evaluate(fused, gray_images, *, roi=None, **overrides):
    """Return the Q_NCIE score of a fused BGR image as a dict.

    gray_images are the float32 [0, 1] grayscale copies of the aligned sources.
    """
    bins = resolve_parameters(**overrides)["bins"]
    fused_gray, region, sources = sharpness._prepare_sources(fused, gray_images, roi)
    labels = [_rank_bins(gray[region].ravel(), bins) for gray in [*sources, fused_gray]]
    total = labels[0].size
    entropies = [_entropy(np.bincount(label, minlength=bins), total, bins) for label in labels]
    k = len(labels)
    correlation = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            joint = np.bincount(labels[i] * bins + labels[j], minlength=bins * bins)
            # Nonlinear correlation coefficient: rank mutual information with log base bins.
            ncc = entropies[i] + entropies[j] - _entropy(joint, total, bins)
            correlation[i, j] = correlation[j, i] = min(max(ncc, 0.0), 1.0)
    eigenvalues = np.linalg.eigvalsh(correlation)
    # The matrix need not be positive semidefinite; drop negative eigenvalues and
    # rescale so they still sum to K.
    eigenvalues = np.clip(eigenvalues, 0, None)
    eigenvalues *= k / eigenvalues.sum()
    share = eigenvalues[eigenvalues > 0] / k
    return {"q_ncie": float(1.0 + np.sum(share * np.log(share)) / np.log(k))}
