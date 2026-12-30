from __future__ import annotations

import numpy as np

_EPS = np.finfo(float).eps


def matlab_colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB ``start:step:stop``, bit-exact (MathWorks ``colonop`` algorithm).

    Interval count is rounded and corrected within ``2*eps*max(|a|,|b|)``; the
    endpoint snaps to ``stop`` when within that tolerance; elements are filled
    symmetrically from both ends (middle element is the endpoint mean).
    """
    a = float(start)
    d = float(step)
    b = float(stop)
    if d == 0 or np.isnan(a) or np.isnan(d) or np.isnan(b):
        return np.array([], dtype=float)
    if (d > 0 and b < a) or (d < 0 and b > a):
        return np.array([], dtype=float)

    tol = 2.0 * _EPS * max(abs(a), abs(b))
    sig = 1.0 if d > 0 else -1.0
    n = int(np.round((b - a) / d))
    if sig * (a + n * d - b) > tol:
        n -= 1
    if n < 0:
        return np.array([], dtype=float)
    c = a + n * d
    if sig * (c - b) > -tol:
        c = b

    x = np.empty(n + 1, dtype=float)
    k = np.arange(n // 2 + 1, dtype=float)
    ki = k.astype(np.int64)
    x[ki] = a + k * d
    x[n - ki] = c - k * d
    if n % 2 == 0:
        x[n // 2] = (a + c) / 2.0
    return x


def knnsearch_1d(x: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """MATLAB knnsearch for 1-D columns; ties take the smallest index."""
    x = np.asarray(x, dtype=float).reshape(-1)
    queries = np.asarray(queries, dtype=float).reshape(-1)
    if x.size == 0:
        return np.full(queries.shape, -1, dtype=int)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    idxs = np.searchsorted(xs, queries)
    idxs = np.clip(idxs, 0, len(xs) - 1)
    left = np.clip(idxs - 1, 0, len(xs) - 1)
    choose_left = np.abs(xs[left] - queries) <= np.abs(xs[idxs] - queries)
    return order[np.where(choose_left, left, idxs)]
