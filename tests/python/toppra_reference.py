"""Unscreened half-planes and full two-bound TOPPRA reference for small tests."""

import numpy as np


def projection_cap(a, b):
    """Eliminate y by comparing every lower bound with every upper bound."""
    negative, positive = b < 0.0, b > 0.0
    coefficients = a[negative, None] * b[positive] - b[negative, None] * a[positive]
    rhs = b[positive] - b[negative, None]
    mask = coefficients > 0.0
    return float(np.min(rhs[mask] / coefficients[mask], initial=np.inf))


def _intersect(coefficients, rhs, lower, upper):
    positive, negative = coefficients > 0.0, coefficients < 0.0
    if np.any((coefficients == 0.0) & (rhs < -1e-12)):
        return 1.0, 0.0
    lower = max(
        lower, float(np.max(rhs[negative] / coefficients[negative], initial=-np.inf))
    )
    upper = min(
        upper, float(np.min(rhs[positive] / coefficients[positive], initial=np.inf))
    )
    return lower, upper


def solve_intervals(a, b, inverse_cap, projected, start_x, end_x):
    """Propagate both endpoints at every node, including intervals containing rest."""
    # Expand both sides and both velocity bounds before the general LP.
    zeros = np.zeros_like(inverse_cap)
    a = np.column_stack((a, -a, inverse_cap, zeros))
    b = np.column_stack((b, -b, zeros, inverse_cap))
    controllable = np.empty((len(a) + 1, 2))
    controllable[-1] = end_x, end_x
    for index in range(len(a) - 1, -1, -1):
        lower, upper = controllable[index + 1]
        aa, bb = a[index], b[index]
        positive, negative = bb > 0.0, bb < 0.0
        rhs = np.ones_like(aa)
        rhs[positive] -= bb[positive] * lower
        rhs[negative] -= bb[negative] * upper
        lo, hi = _intersect(aa, rhs, 0.0, projected[index])
        if not np.isfinite([lo, hi]).all() or lo > hi + 1e-12 * max(abs(lo), abs(hi)):
            raise ValueError(f"path is infeasible near gridpoint {index}")
        controllable[index] = lo, max(lo, hi)
    lower, upper = controllable[0]
    tolerance = 1e-12 * max(start_x, lower, upper)
    if start_x < lower - tolerance or start_x > upper + tolerance:
        raise ValueError("start velocity cannot reach the requested end velocity")

    x = np.empty(len(a) + 1)
    x[0] = start_x
    for index, (aa, bb) in enumerate(zip(a, b)):
        lower, upper = controllable[index + 1]
        product = aa * x[index]
        rounding = 8.0 * np.finfo(float).eps * np.maximum(1.0, np.abs(product))
        residual = 1.0 - product
        rhs = residual + rounding
        if lower == 0.0:
            stop = (np.abs(residual) <= rounding) & (np.abs(bb) * upper > rounding)
            rhs[stop] = 0.0
        lo, hi = _intersect(bb, rhs, lower, upper)
        if lo > hi + 1e-12 * max(abs(lo), abs(hi)):
            raise RuntimeError(f"TOPPRA forward pass failed at gridpoint {index}")
        x[index + 1] = np.clip(hi, lower, upper)
    return x
