"""Mixture (several-peak) predictions: the maths, in plain NumPy.

Some objects fit two answers equally well: for example, the same colours can
belong to a galaxy at redshift 0.3 or at 2.0. One Gaussian can only answer
"about 1.1, very uncertain", a value that is almost certainly wrong. A mixture
density network (Bishop 1994) predicts K Gaussians per target instead, each
with a weight, a mean and a width, so p(target) can have several peaks.

A committee pools the Gaussians of all its members: with M members, every
weight is divided by M and the M x K Gaussians together form one density. The
functions here describe that pooled density. Arrays called ``weights``,
``means`` and ``sigmas`` have shape (objects, Gaussians), and the weights of
each object add up to 1.

* mixture_moments    - mean and standard deviation of the whole density
* mixture_pdf / cdf  - the density and the probability below a value
* mixture_quantiles  - e.g. the 16th and 84th percentiles
* find_peaks         - where the peaks are and how much probability each holds
"""

from __future__ import annotations

import numpy as np

# At most this many peaks are written per object, largest probability first.
MAX_REPORTED_PEAKS = 3
# A peak holding less probability than this is not reported.
MIN_PEAK_PROBABILITY = 0.05
# Two neighbouring bumps count as one peak when the dip between them stays
# above this fraction of the lower bump (committee members never agree
# exactly, which leaves small ripples on what is really one peak).
MERGE_DIP_RATIO = 0.8
# The density is examined at these distances (in widths) from every Gaussian,
# so narrow and wide peaks are both well sampled.
_GRID_OFFSETS = np.array(
    [-4, -3, -2.5, -2, -1.5, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4],
    dtype=np.float64,
)
_ROWS_PER_BLOCK = 512
_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    """Probability of a standard normal value below z."""
    from .neural_network import _torch

    torch, _ = _torch()
    z = np.ascontiguousarray(z, dtype=np.float64)
    return torch.special.ndtr(torch.from_numpy(z)).numpy()


def mixture_moments(weights, means, sigmas) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of the whole mixture, one per object."""
    mean = np.sum(weights * means, axis=1)
    variance = np.sum(
        weights * (np.square(sigmas) + np.square(means - mean[:, None])), axis=1
    )
    return mean, np.sqrt(variance)


def mixture_pdf(x, weights, means, sigmas) -> np.ndarray:
    """Density at x, which has shape (objects, points)."""
    x = np.asarray(x, dtype=np.float64)
    z = (x[:, :, None] - means[:, None, :]) / sigmas[:, None, :]
    height = weights / (sigmas * _SQRT_2PI)
    return np.sum(height[:, None, :] * np.exp(-0.5 * np.square(z)), axis=2)


def mixture_log_pdf(y, weights, means, sigmas) -> np.ndarray:
    """log p(y) for one value per object, safe far away from every peak."""
    z = (np.asarray(y, dtype=np.float64)[:, None] - means) / sigmas
    with np.errstate(divide="ignore"):
        terms = np.log(weights) - np.log(sigmas * _SQRT_2PI) - 0.5 * np.square(z)
    largest = terms.max(axis=1, keepdims=True)
    return largest[:, 0] + np.log(np.sum(np.exp(terms - largest), axis=1))


def mixture_cdf(y, weights, means, sigmas) -> np.ndarray:
    """Probability below y, one value per object."""
    z = (np.asarray(y, dtype=np.float64)[:, None] - means) / sigmas
    return np.sum(weights * _normal_cdf(z), axis=1)


def mixture_quantiles(level: float, weights, means, sigmas) -> np.ndarray:
    """The value with probability ``level`` below it, by bisection."""
    if not 0.0 < level < 1.0:
        raise ValueError("A quantile level must lie between 0 and 1.")
    low = np.min(means - 10.0 * sigmas, axis=1)
    high = np.max(means + 10.0 * sigmas, axis=1)
    for _ in range(50):
        middle = 0.5 * (low + high)
        below = mixture_cdf(middle, weights, means, sigmas) < level
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    return 0.5 * (low + high)


def _separate_peaks(density: np.ndarray, maxima: np.ndarray) -> list[int]:
    """Grid positions of the dips that separate real peaks of one object."""
    peaks = [int(i) for i in maxima]
    dips = [
        left + int(np.argmin(density[left : right + 1]))
        for left, right in zip(peaks, peaks[1:])
    ]
    while dips:
        ratios = [
            density[dip] / min(density[peaks[i]], density[peaks[i + 1]])
            for i, dip in enumerate(dips)
        ]
        shallowest = int(np.argmax(ratios))
        if ratios[shallowest] <= MERGE_DIP_RATIO:
            break
        # Join the lower of the two bumps to the higher one.
        left, right = peaks[shallowest], peaks[shallowest + 1]
        del peaks[shallowest + (1 if density[right] <= density[left] else 0)]
        del dips[shallowest]
    return dips


def _part_moments(weights, means, sigmas, low, high):
    """Probability, mean and width of each density between low and high.

    weights, means and sigmas have shape (pieces, Gaussians); low and high
    hold one edge per piece and may be minus or plus infinity.
    """

    def edge(value):
        # Normal density and probability at an edge; both have simple limits
        # at minus and plus infinity.
        z = (value[:, None] - means) / sigmas
        height = np.exp(-0.5 * np.square(z)) / _SQRT_2PI
        finite = np.where(np.isfinite(value), value, 0.0)[:, None]
        return height, _normal_cdf(z), finite

    low_height, low_below, low_value = edge(low)
    high_height, high_below, high_value = edge(high)
    inside = high_below - low_below
    probability = np.sum(weights * inside, axis=1)
    safe = np.maximum(probability, np.finfo(float).tiny)
    first = means * inside + sigmas * (low_height - high_height)
    centre = np.sum(weights * first, axis=1) / safe
    # Second moment about the centre, which avoids subtracting large numbers.
    middle = centre[:, None]
    shifted = means - middle
    second = (np.square(shifted) + np.square(sigmas)) * inside + sigmas * (
        (low_value - middle + shifted) * low_height
        - (high_value - middle + shifted) * high_height
    )
    variance = np.sum(weights * second, axis=1) / safe
    return probability, centre, np.sqrt(np.maximum(variance, 0.0))


def find_peaks(weights, means, sigmas) -> dict[str, np.ndarray]:
    """Split each object's density into separate peaks.

    The density is cut at the dips between its peaks. For every piece:

    * probability - how much of the total probability it holds
    * centre      - the mean of the density inside the piece
    * sigma       - the standard deviation inside the piece

    With one peak these are 1, the mean and the standard deviation of the
    whole density. Returns "count" (objects,) and "centre", "probability" and
    "sigma" with shape (objects, MAX_REPORTED_PEAKS), most probable first and
    NaN where an object has fewer peaks.
    """
    weights, means, sigmas = (
        np.asarray(a, dtype=np.float64) for a in (weights, means, sigmas)
    )
    rows = len(weights)
    shape = (rows, MAX_REPORTED_PEAKS)
    count = np.ones(rows, dtype=int)
    centre, probability, sigma = (np.full(shape, np.nan) for _ in range(3))
    overall_mean, overall_sigma = mixture_moments(weights, means, sigmas)
    centre[:, 0], sigma[:, 0], probability[:, 0] = overall_mean, overall_sigma, 1.0
    for start in range(0, rows, _ROWS_PER_BLOCK):
        part = slice(start, min(start + _ROWS_PER_BLOCK, rows))
        w, m, s = weights[part], means[part], sigmas[part]
        grid = (m[:, :, None] + s[:, :, None] * _GRID_OFFSETS).reshape(len(w), -1)
        grid.sort(axis=1)
        density = mixture_pdf(grid, w, m, s)
        inner = density[:, 1:-1]
        # ">" on one side only, so a flat top is counted once.
        is_peak = (inner > density[:, :-2]) & (inner >= density[:, 2:])
        owners, lows, highs = [], [], []
        for row in np.flatnonzero(is_peak.sum(axis=1) > 1):
            dips = _separate_peaks(density[row], np.flatnonzero(is_peak[row]) + 1)
            if dips:
                cuts = grid[row, dips].tolist()
                owners += [row] * (len(cuts) + 1)
                lows += [-np.inf, *cuts]
                highs += [*cuts, np.inf]
        if not owners:
            continue
        owner = np.array(owners)
        pieces = _part_moments(
            w[owner], m[owner], s[owner], np.array(lows), np.array(highs)
        )
        # By object, and within each object the most probable piece first.
        order = np.lexsort((-pieces[0], owner))
        rank: dict[int, int] = {}
        for index in order:
            target = int(start + owner[index])
            place = rank.get(target, 0)
            if place and pieces[0][index] < MIN_PEAK_PROBABILITY:
                continue
            rank[target] = place + 1
            count[target] = place + 1
            if place < MAX_REPORTED_PEAKS:
                probability[target, place] = pieces[0][index]
                centre[target, place] = pieces[1][index]
                sigma[target, place] = pieces[2][index]
    return {
        "count": count,
        "centre": centre,
        "probability": probability,
        "sigma": sigma,
    }


def density_curve(weights, means, sigmas, points: int = 160):
    """(x, density) of one object for drawing; arrays of shape (Gaussians,)."""
    one = tuple(np.asarray(a, dtype=np.float64)[None, :] for a in (weights, means, sigmas))
    low = mixture_quantiles(0.001, *one)[0]
    high = mixture_quantiles(0.999, *one)[0]
    margin = 0.05 * (high - low)
    low, high = low - margin, high + margin
    # Even spacing for a smooth line, plus points around every Gaussian so a
    # narrow peak is not cut off.
    around = (one[1][0][:, None] + one[2][0][:, None] * np.linspace(-2, 2, 9)).ravel()
    x = np.unique(
        np.concatenate(
            [np.linspace(low, high, points), around[(around > low) & (around < high)]]
        )
    )
    return x, mixture_pdf(x[None, :], *one)[0]


def describe_density(target: str, weights, means, sigmas) -> dict:
    """One object's curve, mean and peaks as plain numbers, for drawing."""
    one = tuple(np.asarray(a, dtype=np.float64)[None, :] for a in (weights, means, sigmas))
    x, density = density_curve(weights, means, sigmas)
    found = find_peaks(*one)
    shown = min(int(found["count"][0]), MAX_REPORTED_PEAKS)
    return {
        "target": target,
        "mean": float(mixture_moments(*one)[0][0]),
        "x": x.tolist(),
        "density": density.tolist(),
        "peaks": [
            {name: float(found[name][0, i]) for name in ("centre", "probability", "sigma")}
            for i in range(shown)
        ],
    }
