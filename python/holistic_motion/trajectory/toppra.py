"""Dependency-free TOPPRA-style path time parametrization.

The implementation uses the standard path dynamics ``x = s_dot**2`` and
``x[i+1] = x[i] + 2 * ds[i] * u[i]``.  A backward controllable-set pass is
followed by a greedy forward pass.  Conservative polynomial bounds enforce
joint velocity and acceleration limits throughout each path interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Integral

import numpy as np

from .._validation import finite_scalar, real_array

_MAX_FLOAT = np.finfo(float).max
_MAX_PATH_SPEED = np.sqrt(_MAX_FLOAT)
# At this time scale the reciprocal of four times the largest physical
# squared speed, in solver units, has a normal square.
_MIN_CAP_SCALE = 2.0 * _MAX_PATH_SPEED * np.finfo(float).tiny ** 0.25
# Below this speed, adjacent float64 speeds can have a subnormal
# difference of squares. A binary shift keeps that difference normal
# down to the smallest accepted speed (about 2**-537).
_MIN_SPEED_SUM = 2.0 * np.sqrt(np.finfo(float).tiny / np.finfo(float).eps)
_SLOW_SPEED_FACTOR = 2.0**64
# The rounded reciprocal of the largest float is 2**-1024. Even equality
# gives an infinite cap when inverted.
_MIN_INVERSE_CAP = 1.0 / float(np.finfo(float).max)
_LARGE_GEOMETRY = np.sqrt(np.finfo(float).max) / 16.0
# Below this magnitude, even a relative shift of one machine epsilon
# is subnormal. A 128-bit shift brings the smallest float64 difference
# to 2**-946, leaving room for interval coefficients and their rounding.
_SMALL_GEOMETRY = np.finfo(float).tiny / np.finfo(float).eps
_SMALL_COORDINATE_UNIT = 2.0**-128
_END_DISTANCE = sqrt(np.finfo(float).eps)
_GRID_ROUNDOFF = 8.0 * np.finfo(float).eps
_TRANSITION_ROUNDOFF = 8.0 * np.finfo(float).eps
_PROJECTION_ROUNDOFF = 128.0 * np.finfo(float).eps


def _scale_units(
    value: np.ndarray,
    coordinate_scale: np.ndarray,
    speed_scale: float | np.ndarray,
    order: int,
    *,
    divisors: tuple = (),
) -> np.ndarray:
    """Combine coordinate/time units without overflowing intermediate scales."""

    mantissa, exponent = np.frexp(value)
    coordinate_mantissa, coordinate_exponent = np.frexp(coordinate_scale)
    speed_mantissa, speed_exponent = np.frexp(speed_scale)
    mantissa = mantissa * coordinate_mantissa
    exponent = exponent + coordinate_exponent
    for divisor in divisors:
        divisor_mantissa, divisor_exponent = np.frexp(divisor)
        mantissa = mantissa / divisor_mantissa
        exponent = exponent - divisor_exponent
    mantissa = mantissa * speed_mantissa**order
    exponent = exponent + order * speed_exponent
    with np.errstate(under="ignore"):
        return np.ldexp(mantissa, exponent)


def _physical_derivative(value, scale, limit, order, *, speed=None):
    """Restore physical units, allowing for rounding at the largest float."""
    with np.errstate(over="ignore"):
        if speed is None:
            result = value * scale
        else:
            result = _scale_units(value, scale, speed, order)
        bad = ~np.isfinite(result)
        if not bad.any():
            return result
        # A limiting value may round to infinity. Check the actual error
        # one exponent lower, and retain the sign at the physical limit.
        if speed is None:
            left, right = np.broadcast_arrays(value, scale)
            half = (0.5 * left[bad]) * right[bad]
        else:
            half = _scale_units(value, scale, speed, order, divisors=(2.0,))[bad]
        bound = np.broadcast_to(limit, result.shape)[bad]
        tolerance = 1e-10 if order == 1 else 1e-8
        if not (np.abs(half) <= (0.5 + 0.5 * tolerance) * bound).all():
            raise ValueError("physical motion exceeds the finite range")
        result[bad] = np.copysign(bound, half)
        return result


class _NaturalCubicPath:
    """Small vector-valued natural cubic spline with analytic derivatives."""

    def __init__(self, grid: np.ndarray, values: np.ndarray) -> None:
        self.grid = grid
        h = np.diff(grid)
        if not np.isfinite(h).all() or np.any(h <= 0.0):
            raise ValueError("waypoint parameters must increase strictly")
        delta = np.diff(values, axis=0)
        self.a = values[:-1].copy()
        self._coefficient_scale = None
        self._normalized_coefficients = None
        normalized = np.any(np.abs(delta) > _LARGE_GEOMETRY)
        if not normalized:
            with np.errstate(over="ignore", invalid="ignore"):
                slopes = delta / h[:, None]
                self.b, self.c, self.d = self._derivative_coefficients(h, slopes)
            normalized = not all(
                np.isfinite(block).all() for block in (self.b, self.c, self.d)
            )
        if normalized:
            # The spline solve is linear in each coordinate. Normalize its
            # differences, preserving large offsets in a and small axes
            # independently, before restoring the final coefficients.
            scale = np.max(np.abs(delta), axis=0)
            scale = np.where(scale > 0.0, scale, 1.0)
            with np.errstate(over="ignore", invalid="ignore"):
                slopes = (delta / scale) / h[:, None]
                blocks = self._derivative_coefficients(h, slopes)
                self.b, self.c, self.d = (block * scale for block in blocks)
            if not all(np.isfinite(block).all() for block in (self.b, self.c, self.d)):
                raise ValueError("spline derivative coefficients must be finite")
            self._coefficient_scale = scale
            self._normalized_coefficients = blocks

    def _restore_coordinates(self, units: np.ndarray) -> None:
        """Keep the solved coefficients for sampling in normalized units."""
        if self._coefficient_scale is None:
            self._normalized_coefficients = self.b, self.c, self.d
            self._coefficient_scale = units
        else:
            self._coefficient_scale *= units
        with np.errstate(under="ignore"):
            self.a *= units
            self.b, self.c, self.d = (v * units for v in (self.b, self.c, self.d))

    @staticmethod
    def _derivative_coefficients(h, slopes):
        count = h.size + 1
        second = np.zeros((count, slopes.shape[1]), dtype=slopes.dtype)
        if count > 2:
            # Natural endpoints have zero second derivatives.
            _NaturalCubicPath._solve_interior(h, slopes, second[1:-1])
        return (
            slopes - h[:, None] * (2.0 * second[:-1] + second[1:]) / 6.0,
            second[:-1] / 2.0,
            np.diff(second, axis=0) / (6.0 * h[:, None]),
        )

    @staticmethod
    def _solve_interior(h, slopes, interior):
        """Solve the tridiagonal system for all interior second derivatives."""
        rows, width = interior.shape
        diagonal = 2.0 * (h[:-1] + h[1:])
        edge = h[1:-1]
        # Batch only long systems with enough rows to offset the extra
        # memory traffic. Use NumPy row operations for wide rows or when
        # scalar views cannot preserve the dtype or underflow reporting.
        use_blocks = rows >= 256 and interior.size >= 4096 and width <= 256
        if (
            not (h.dtype == slopes.dtype == np.float64)
            or not h.flags.aligned
            or np.geterr()["under"] != "ignore"
            or (width > 12 and not use_blocks)
        ):
            rhs = 6.0 * np.diff(slopes, axis=0)
            for i, value in enumerate(edge):
                factor = value / diagonal[i]
                diagonal[i + 1] -= factor * value
                rhs[i + 1] -= factor * rhs[i]
            interior[-1] = rhs[-1] / diagonal[-1]
            for i in range(rows - 2, -1, -1):
                interior[i] = (rhs[i] - edge[i] * interior[i + 1]) / diagonal[i]
            return

        # The interior matrix is strictly diagonally dominant. Factor it
        # once for all coordinates using scalar operations on float64 views.
        pivots = memoryview(diagonal)
        edges = memoryview(edge)
        multipliers = np.empty_like(edge)
        factors = memoryview(multipliers)
        for i, value in enumerate(edges):
            factor = value / pivots[i]
            factors[i] = factor
            pivots[i + 1] -= factor * value
        np.subtract(slopes[1:], slopes[:-1], out=interior)
        interior *= 6.0
        if use_blocks:
            work = np.empty_like(interior)
            _NaturalCubicPath._substitute_blocks(interior, work, multipliers)
            _NaturalCubicPath._substitute_blocks(
                work[::-1], interior[::-1], edge[::-1], diagonal[::-1]
            )
            return

        # For narrow matrices, avoid invoking NumPy twice for every row.
        for column in interior.T:
            x = memoryview(column)
            value = x[0]
            for i, factor in enumerate(factors, 1):
                x[i] = value = x[i] - factor * value
            x[-1] = value = x[-1] / pivots[-1]
            for i in range(rows - 2, -1, -1):
                x[i] = value = (x[i] - edges[i] * value) / pivots[i]

    @staticmethod
    def _substitute_blocks(rhs, result, edge, diagonal=None):
        """Solve x[i] = (rhs[i] - edge[i-1]*x[i-1]) / diagonal[i].

        Each block depends only on the last row of its predecessor. Predict
        those rows with independent sweeps and accept each block only if its
        actual input matches bit for bit, including the sign of zero.
        """
        # For uniform grids, the multiplier approaches 2 - sqrt(3). Forty
        # rows usually erase the effect of a provisional zero input.
        step = 40
        tails = result[step - 1 : -1 : step]
        tails.fill(0.0)
        for _ in range(2):
            seeds = tails.copy()
            result[::step] = rhs[::step]
            result[step::step] -= edge[step - 1 :: step, None] * seeds
            if diagonal is not None:
                result[::step] /= diagonal[::step, None]
            for offset in range(1, step):
                rows = slice(offset, None, step)
                previous = result[offset - 1 : -1 : step]
                result[rows] = rhs[rows] - edge[offset - 1 :: step, None] * previous
                if diagonal is not None:
                    result[rows] /= diagonal[rows, None]
            if np.array_equal(seeds.view(np.uint64), tails.view(np.uint64)):
                return

        # A single nonzero row in an otherwise flat stretch can propagate
        # much further. Check the live tails in order so corrections carry
        # through as many blocks as necessary.
        for index, seed in enumerate(seeds, 1):
            if np.array_equal(seed.view(np.uint64), tails[index - 1].view(np.uint64)):
                continue
            first = index * step
            for i in range(first, min(first + step, len(rhs))):
                result[i] = rhs[i] - edge[i - 1] * result[i - 1]
                if diagonal is not None:
                    result[i] /= diagonal[i]

    def evaluate(self, value: np.ndarray, order: int = 0) -> np.ndarray:
        if order not in (0, 1, 2):
            raise ValueError("spline derivative order must be 0, 1, or 2")
        if self._coefficient_scale is not None:
            return self.evaluate_all(value)[order]
        index, delta = self._segments(value)
        if order == 0:
            return self.a[index] + delta * (
                self.b[index] + delta * (self.c[index] + delta * self.d[index])
            )
        if order == 1:
            return self.b[index] + delta * (
                2.0 * self.c[index] + 3.0 * delta * self.d[index]
            )
        if order == 2:
            return 2.0 * self.c[index] + 6.0 * delta * self.d[index]

    def evaluate_all(
        self, value: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate position and both derivatives with one segment lookup."""

        position, first, second = self._evaluate(value)
        if self._coefficient_scale is not None:
            with np.errstate(under="ignore"):
                first = first * self._coefficient_scale
                second = second * self._coefficient_scale
        return position, first, second

    def _evaluate(
        self, value: float | np.ndarray, *, position=None, second=None, scratch=None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Keep large-coordinate derivatives normalized until needed."""

        coefficients = self._normalized_coefficients
        if coefficients is None:
            coefficients = (self.b, self.c, self.d)
        # Index one coefficient row without gathering a copy. Keep
        # array arithmetic for mixed dtypes to preserve promotion.
        direct = np.isscalar(value) and self.grid.dtype == self.a.dtype == np.float64
        if (
            position is None
            and second is None
            and (direct or (self.a.shape[1] == 1 and np.size(value) == 1))
        ):
            if direct:
                value = float(value)
                i = self.grid[1:-1].searchsorted(value, side="right")
                delta = value - self.grid[i]
            else:
                index, delta = self._segments(value)
                i = index[0]
            row = slice(i, i + 1)
            a = self.a[row]
            b, c, d = coefficients[0][row], coefficients[1][row], coefficients[2][row]
            correction = delta * (b + delta * (c + delta * d))
            if self._coefficient_scale is not None:
                with np.errstate(under="ignore"):
                    correction *= self._coefficient_scale
            position = a + correction
            first, second = self._row_derivatives(delta, b, c, d)
            return position, first, second
        index, delta = self._segments(value)
        # Gather the cubic and quadratic coefficients first. Expand the
        # local offset once for contiguous Horner steps across joints.
        # Non-raising take writes directly into a supplied row block.
        c = coefficients[1].take(index, axis=0, mode="clip", out=scratch)
        d = coefficients[2].take(index, axis=0, mode="clip", out=second)
        if d.shape[1] == 1:
            offsets = delta
        else:
            offsets = (
                position
                if position is not None
                else np.empty(d.shape, dtype=delta.dtype)
            )
            offsets[:] = delta
        # Delay the constant and linear terms. After q_ss is complete
        # the quadratic coefficient buffer can hold b for both q and q_s.
        correction = offsets * d
        correction += c
        correction *= offsets
        c *= 2.0
        first = (3.0 * delta) * d
        first += c
        first *= offsets
        d *= 6.0 * delta
        d += c
        b = coefficients[0].take(index, axis=0, mode="clip", out=c)
        first += b
        correction += b
        correction *= offsets
        if self._coefficient_scale is not None:
            with np.errstate(under="ignore"):
                correction *= self._coefficient_scale
        del offsets
        a = self.a.take(index, axis=0, mode="clip", out=position)
        a += correction
        return a, first, d

    @staticmethod
    def _row_derivatives(delta, b, c, d):
        twice_c = 2.0 * c
        first = b + delta * (twice_c + (3.0 * delta) * d)
        second = twice_c + (6.0 * delta) * d
        return first, second

    def _segments(self, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        query = np.asarray(value, dtype=float).reshape(-1)
        # Only interior knots separate segments. Searching them directly
        # also assigns extrapolated values to the first or last segment.
        index = self.grid[1:-1].searchsorted(query, side="right")
        delta = (query - self.grid[index])[:, None]
        return index, delta


def _default_grid(knots: np.ndarray, grid_size: int) -> np.ndarray:
    """Subdivide each segment, preserving spline knots exactly."""

    if not isinstance(grid_size, Integral) or isinstance(grid_size, bool):
        raise TypeError("grid_size must be an integer")
    grid_size = int(grid_size)
    if grid_size < 2:
        raise ValueError("grid_size must be at least two")
    if grid_size > np.iinfo(np.intp).max // knots.itemsize:
        raise ValueError("grid_size is too large for a NumPy array")
    if knots.size == 2:
        return np.linspace(0.0, 1.0, grid_size)

    # Merging a uniform grid with nearly identical spline knots can create
    # intervals whose arrival times are indistinguishable.
    widths = np.diff(knots)
    requested = widths * (grid_size - 1)
    nearest = np.rint(requested)
    requested = np.where(
        np.abs(requested - nearest)
        <= 64.0 * np.finfo(float).eps * np.maximum(1.0, requested),
        nearest,
        requested,
    )
    counts = np.maximum(1, np.ceil(requested).astype(np.intp))
    if counts.max() == 1:
        return knots

    # Reproduce linspace(..., endpoint=False) on all segments together.
    # Reset the index at every knot and multiply by that segment's step.
    ends = np.cumsum(counts)
    grid = np.arange(ends[-1] + 1, dtype=float)
    grid[:-1] -= np.repeat(ends - counts, counts)
    grid[:-1] *= np.repeat(widths / counts, counts)
    grid[:-1] += np.repeat(knots[:-1], counts)
    grid[-1] = knots[-1]
    return grid


def _interval_blocks(count: int, width: int):
    """Limit scratch storage to about 16K values per control or one row."""
    chunk = max(1, (1 << 14) // width)
    for begin in range(0, count, chunk):
        yield slice(begin, min(count, begin + chunk))


def _axis_magnitudes(values: np.ndarray) -> np.ndarray:
    """Maximum magnitude per joint without a grid-sized absolute-value copy."""
    return np.maximum(values.max(axis=(0, 1)), -values.min(axis=(0, 1)))


def _positive_vector(value: Sequence[float], dof: int, name: str) -> np.ndarray:
    result = real_array(value, name=name, copy=True).reshape(-1)
    if result.shape != (dof,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector of size {dof}")
    if np.any(result <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    return result


def _limiting_strips(a, b, inverse_cap):
    """Omit controls with slack even at both squared-speed limits."""
    # On every row x,y <= 1/inverse_cap. If |a| and b are at most
    # inverse_cap/4, then |a*x + b*y| <= 1/2. Try the row with the
    # loosest speed bound first to rule out a reduction cheaply.
    row = inverse_cap.argmin()
    limit = 0.25 * float(inverse_cap[row])
    if limit <= 0.0 or b[row].min() > limit:
        return None
    inactive = np.ones(a.shape[1], dtype=bool)
    with np.errstate(under="ignore"):
        for rows in _interval_blocks(len(a), a.shape[1]):
            limits = 0.25 * inverse_cap[rows, None]
            inactive &= np.all(
                (np.abs(a[rows]) <= limits) & (b[rows] <= limits), axis=0
            )
            if not inactive.any():
                return None
    return np.flatnonzero(~inactive)


def _velocity_profile(a, b, inverse_cap, start_x, end_x) -> np.ndarray | None:
    """Solve independent node caps when every acceleration strip has slack."""
    # Keep the reciprocal caps, half-caps and products in range.
    if not (
        inverse_cap.min() >= 4.0 * np.finfo(float).tiny
        and inverse_cap.max() <= _MAX_PATH_SPEED
    ):
        return None
    # Each interval bounds x and y by 1/inverse_cap. If |a| and b
    # are both below inverse_cap/2, then |a*x + b*y| < 1 everywhere
    # in that box. Leave room for projection and transition rounding.
    for rows in _interval_blocks(len(a), a.shape[1]):
        limit = (0.5 - _PROJECTION_ROUNDOFF) * inverse_cap[rows, None]
        if not ((b[rows] <= limit).all() and (np.abs(a[rows]) <= limit).all()):
            return None
    # Leave any boundary tolerance decision to the full interval solve.
    caps = 1.0 / inverse_cap
    if start_x > caps[0] or end_x > caps[-1]:
        return None

    # The outgoing interval supplies the backward cap. Round the incoming
    # limit exactly as the forward pass does before intersecting the two.
    x = np.empty(len(a) + 1)
    x[0], x[-1] = start_x, end_x
    incoming = (1.0 + _TRANSITION_ROUNDOFF) / inverse_cap[:-1]
    np.minimum(caps[1:], incoming, out=x[1:-1])
    return x


def _intersect_bounds(a, b, lower, upper, cap, negative):
    """Intersect |a*x + b*y| <= 1 with the controllable y interval."""

    # The strips are oriented so that b >= 0. Their positive side
    # uses the least possible y, the negative side the greatest y.
    rhs = 1.0 - b * lower
    if negative is None:
        # All a are negative. Both ends use the entire row.
        lo = max(0.0, float((rhs / a).max()))
        hi = min(cap, float(((-1.0 - b * upper) / a).min()))
        return lo, hi
    nonzero = a != 0.0
    if (~nonzero & (rhs < -1e-12)).any():
        return 1.0, 0.0
    lo = max(0.0, float((rhs[negative] / a[negative]).max(initial=-np.inf)))
    rhs[negative] = -1.0 - b[negative] * upper
    hi = min(cap, float((rhs[nonzero] / a[nonzero]).min(initial=np.inf)))
    return lo, hi


def _transition_limits(rhs, coefficients, valid):
    if valid is None:
        rhs /= coefficients
        return rhs.min(axis=-1)
    np.divide(rhs, coefficients, out=rhs, where=valid)
    return rhs.min(axis=-1, where=valid, initial=np.inf)


def _forward_limits(a, b, x, stop_cap, valid):
    # Apply rounding before division so a tiny coefficient cannot amplify
    # a dimensionless residual at a projected boundary.
    rhs = a * x
    rounding = _TRANSITION_ROUNDOFF * np.maximum(1.0, np.abs(rhs))
    np.subtract(1.0, rhs, out=rhs)
    if stop_cap is None:
        rhs += rounding
    else:
        stop = (np.abs(rhs) <= rounding) & (b * stop_cap > rounding)
        rhs += rounding
        rhs[stop] = 0.0
    return _transition_limits(rhs, b, valid)


def _predict_ramp(a, b, caps, start, *, forward):
    """Predict the squared speeds on long acceleration or braking ramps.

    These guesses only select inputs for a batch of full strip evaluations.
    A wrong choice of active strip costs another evaluation, just like
    a missed cap. It cannot change a speed or make a constraint inactive.
    """
    # On fine grids a is often close to -b. Approximate the squared-speed
    # change by the bound on a step from rest. On short ramps it costs
    # less to correct missed caps than to build another prediction.
    minimum_steps = 32
    if len(caps) < minimum_steps or not (
        a.dtype == b.dtype == caps.dtype == np.float64
    ):
        return caps
    # In either direction, visit rows starting at the known speed.
    left, right, high = (a, b, caps) if forward else (b[::-1], a[::-1], caps[::-1])
    initial = float(right[0].max() if forward else -right[0].min())
    if initial <= 0.0 or initial * (float(high[0]) - float(start)) < minimum_steps:
        return caps

    # Only estimates are computed here. An unbounded step or an overflow
    # ends the initial ramp. The caller checks all actual intersections.
    with np.errstate(all="ignore"):
        scale = right.max(axis=1) if forward else -right.min(axis=1)
        predictions = np.full(len(high) + 1, np.inf)
        predictions[0] = start
        np.divide(1.0, scale, out=predictions[1:], where=scale > 0.0)
        np.cumsum(predictions, out=predictions)
        reached = predictions[1:] >= high
        count = int(reached.argmax()) + 1 if reached.any() else len(high)
        del scale, reached

        # A cap at i limits a later estimate to cap[i] + step_sum[j]
        # - step_sum[i]. Keep the smallest such offset. Extend the
        # prediction only if enough later nodes lie below their own caps.
        passes = 2
        if len(high) - count >= minimum_steps and count >= minimum_steps // 2:
            tail = predictions[count:]
            offsets = high[count - 1 :] - tail
            best = np.minimum.accumulate(offsets)
            ramps = np.flatnonzero(best < offsets)
            if ramps.size >= max(minimum_steps, len(tail) // 12):
                tail += best
                count += int(ramps[-1])
                passes = 3
            del tail, offsets, best, ramps
        if count < minimum_steps:
            return caps
        predictions[count + 1 :] = high[count:]

        # Repeating the same strip choices gives the same scalar recurrence
        # from the fixed block input. Stop refining once the choices agree.
        # Memory views keep this recurrence in Python floats.
        sign = 1.0 if forward else -1.0
        rounding = float(_TRANSITION_ROUNDOFF)
        values = memoryview(predictions)
        for block in _interval_blocks(count, a.shape[1]):
            divisor = right[block]
            invalid = divisor <= 0.0 if forward else divisor >= 0.0
            rows = np.arange(block.start, block.stop)
            limits = memoryview(high[block])
            previous = None
            for _ in range(passes):
                bounds = left[block] * predictions[block, None]
                np.subtract(sign, bounds, out=bounds)
                np.divide(bounds, divisor, out=bounds, where=~invalid)
                bounds[invalid] = np.inf
                active = bounds.argmin(axis=1)
                del bounds
                if previous is not None and np.array_equal(active, previous):
                    break
                previous = active
                p = memoryview(left[rows, active])
                q = memoryview(right[rows, active])
                value = values[block.start]
                for i, (input_coef, output_coef, cap) in enumerate(
                    zip(p, q, limits), block.start + 1
                ):
                    if sign * output_coef > 0.0:
                        product = input_coef * value
                        rhs = sign - product
                        if forward:
                            rhs += rounding * max(1.0, abs(product))
                        bound = rhs / output_coef
                        if forward and bound <= 0.0:
                            cap = 0.0
                        elif bound < cap:
                            cap = bound
                    values[i] = value = cap
    return predictions[1:] if forward else predictions[:0:-1]


def _batch_limits(a, b, valid, caps, speeds, *, forward, lower=None):
    """Predict and check transitions, revisiting only changed inputs."""
    if forward:
        inputs, outputs = speeds[:-1], speeds[1:]
        initial = speeds[0]
    else:
        inputs, outputs = speeds[1:], speeds[:-1]
        initial = speeds[-1]
    guess = _predict_ramp(a, b, caps, initial, forward=forward)
    outputs[:] = guess
    # All rows in one sweep use the same snapshot. A changed output
    # invalidates the adjacent input in the direction of travel.
    selected = None
    count = len(a)
    bounds = np.empty(count)
    # Indexing individual rows pays off only on longer, narrow grids.
    max_retries = 8 if count >= 48 and a.shape[1] <= 64 else 0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for step in range(max_retries + 1):
            for block in _interval_blocks(count, a.shape[1]):
                rows = block if selected is None else selected[block]
                values = inputs[rows, None]
                mask = None if valid is None else valid[rows]
                if forward:
                    bounds[rows] = _forward_limits(a[rows], b[rows], values, None, mask)
                else:
                    bounds[rows] = _transition_limits(
                        -1.0 - b[rows] * values, a[rows], mask
                    )
            if forward:
                # Keep raw maxima for checking the opposite side of the
                # intersection before clamping speeds to the lower bounds.
                np.minimum(bounds, caps, out=bounds)
                floor = 0.0 if lower is None else lower[1:]
                np.maximum(bounds, floor, out=outputs)
            else:
                np.minimum(caps, bounds, out=outputs)
            # A few simultaneous corrections save scalar solves on many
            # short chains. Leave long chains to sequential propagation.
            if step == max_retries:
                break
            if forward:
                selected = np.flatnonzero(outputs[:-1] != guess[:-1])
                selected += 1
            else:
                selected = np.flatnonzero(outputs[1:] != guess[1:])
            if selected.size < 6 or selected.size > count - 4:
                break
            count = selected.size
            guess = outputs.copy()
    return guess, bounds if forward else None


def _backward_maxima(a, b, caps, coupled, all_coupled, values):
    """Propagate upper bounds on x, or on -x, using the negative a coefficients."""
    if not coupled.any():
        values[:-1] = caps
        return
    if all_coupled.all():
        coupled = None
    guess, _ = _batch_limits(a, b, coupled, caps, values, forward=False)
    # A changed successor affects only its predecessors up to the next
    # exact match. Skip the runs already checked by the batch.
    index = len(a)
    for start in np.flatnonzero(values[1:-1] != guess[1:])[::-1]:
        if start >= index:
            continue
        index = int(start)
        while index >= 0 and isfinite(values[index + 1]):
            mask = None if all_coupled[index] else coupled[index]
            before = _transition_limits(
                -1.0 - b[index] * values[index + 1], a[index], mask
            )
            values[index] = min(caps[index], before)
            if values[index] == guess[index]:
                break
            index -= 1


def _moving_bounds(a, b, inverse_cap, caps, coupled, all_coupled, lower, upper) -> int:
    """Solve a suffix with a moving endpoint and return the unsolved prefix length."""
    count = len(a)
    minimum_steps = 48
    if count < minimum_steps or not (a.dtype == b.dtype == caps.dtype == np.float64):
        return count
    # With a close to -b, squared speed can change by about 1 / max(b)
    # per step. Avoid estimating the length from one tiny final interval.
    steps = float(b[-8:].max(axis=1).min()) * float(upper[-1])
    if steps < minimum_steps:
        return count
    # A tight cap just before the endpoint can make the request infeasible.
    # Check those intersections in order to avoid a speculative full pass.
    preview = int(min(count, steps / 2.0))
    if caps[-preview:].min() < upper[-1]:
        return count
    # Allow for a longer ramp. The caller continues from the exact
    # bounds at the split even if this estimate falls short.
    start = int(max(0.0, count - 2 * steps))
    a, b, caps = a[start:], b[start:], caps[start:]
    coupled, all_coupled = coupled[start:], all_coupled[start:]
    lower, upper = lower[start:], upper[start:]
    # For a < 0, -lo_x = min(0, min((-1 - b * (-lo_y)) / a)).
    # Negating the lower bounds gives the same recurrence as for the
    # upper bounds. Restore positive zeros where rest is reachable.
    lower[-1] = -upper[-1]
    _backward_maxima(a, b, np.zeros_like(caps), coupled, all_coupled, lower)
    np.abs(lower, out=lower)
    if (
        not np.isfinite(lower).all()
        or (1.0 - inverse_cap[start:] * lower[1:] < -1e-12).any()
    ):
        return count
    # For nonnegative a, the smallest successor speed squared gives
    # the least restrictive cap. The rest case is already in caps.
    mixed_rows = np.flatnonzero((~all_coupled) & (lower[1:] > 0.0))
    if mixed_rows.size:
        caps = caps.copy()
        for block in _interval_blocks(mixed_rows.size, a.shape[1]):
            rows = mixed_rows[block]
            aa = a[rows]
            rhs = 1.0 - b[rows] * lower[rows + 1, None]
            if ((aa == 0.0) & (rhs < -1e-12)).any():
                return count
            caps[rows] = np.minimum(caps[rows], _transition_limits(rhs, aa, aa > 0.0))
            if (caps[rows] < 0.0).any():
                return count
    _backward_maxima(a, b, caps, coupled, all_coupled, upper)
    # A small inversion can require lifting hi to lo. Defer any such
    # repairs and all error reporting to the ordered intersections.
    if np.isfinite(upper).all() and (lower <= upper).all():
        return start
    return count


def _controllable_bounds(
    a: np.ndarray,
    b: np.ndarray,
    inverse_cap: np.ndarray,
    projected: np.ndarray,
    end_x: float,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Propagate controllable squared-speed intervals from the end of the path."""

    # For any nonnegative y, each positive a bounds x by 1/a.
    # The independent velocity limit bounds both x and y.
    fixed = np.maximum(a.max(axis=1, initial=0.0), inverse_cap)
    caps = np.divide(1.0, fixed, out=np.full_like(fixed, np.inf), where=fixed > 0.0)
    np.minimum(caps, projected, out=caps)
    prefix = len(a)
    coupled = a < 0.0
    all_coupled = coupled.all(axis=1)
    upper = np.empty(prefix + 1)
    upper[-1] = end_x
    lower = None
    if end_x > 0.0:
        lower = np.empty_like(upper)
        prefix = _moving_bounds(
            a, b, inverse_cap, caps, coupled, all_coupled, lower, upper
        )
        lower[:prefix] = 0.0
        lower[-1] = end_x
        while prefix and lower[prefix] > 0.0:
            index = prefix - 1
            if 1.0 - inverse_cap[index] * lower[prefix] < -1e-12:
                raise ValueError(f"path is infeasible near gridpoint {index}")
            negative = None if all_coupled[index] else coupled[index]
            lo, hi = _intersect_bounds(
                a[index], b[index], lower[prefix], upper[prefix], caps[index], negative
            )
            if not (isfinite(lo) and isfinite(hi)) or lo > hi + 1e-12 * max(
                abs(lo), abs(hi)
            ):
                raise ValueError(f"path is infeasible near gridpoint {index}")
            lower[index], upper[index] = lo, max(lo, hi)
            prefix = index
        if not prefix:
            return lower, upper

    # Once the successor includes rest, x = y = 0 makes rest feasible at
    # every earlier node as well. For a >= 0, y = 0 is least restrictive.
    # Negative a couples x to the successor's upper bound.
    _backward_maxima(
        a[:prefix],
        b[:prefix],
        caps[:prefix],
        coupled[:prefix],
        all_coupled[:prefix],
        upper[: prefix + 1],
    )
    invalid = (upper[:prefix] < 0.0) | ~np.isfinite(upper[:prefix])
    if invalid.any():
        index = int(np.flatnonzero(invalid)[-1])
        raise ValueError(f"path is infeasible near gridpoint {index}")
    return lower, upper


def _check_forward_bounds(a, b, inverse_cap, x, lower, reachable):
    """Check the other side of each moving-boundary forward intersection."""

    # The opposite side of each strip can only raise the minimum y.
    # Once all maxima are known these checks are independent across rows.
    # Test the raw maximum before clamping y to the successor floor.
    for rows in _interval_blocks(len(a), a.shape[1]):
        product = a[rows] * x[rows, None]
        rounding = _TRANSITION_ROUNDOFF * np.maximum(1.0, np.abs(product))
        bb = b[rows]
        fixed = bb == 0.0
        failed = (fixed & ((1.0 - product) + rounding < -1e-12)).any(axis=1)
        speed = inverse_cap[rows] * x[rows]
        failed |= (
            (1.0 - speed) + _TRANSITION_ROUNDOFF * np.maximum(1.0, speed)
        ) < -1e-12
        # -a*x - b*y <= 1 gives a lower bound wherever b > 0.
        # Rounding a stop at a zero successor floor cannot raise that floor.
        rhs = (-1.0 - product) - rounding
        np.divide(rhs, bb, out=rhs, where=~fixed)
        rhs[fixed] = -np.inf
        lo = np.maximum(lower[rows], rhs.max(axis=1))
        hi = reachable[rows]
        # A positive infinite lower bound or negative infinite upper
        # bound precludes every finite successor. Do not compare infinities
        # using a relative tolerance.
        tolerance = 1e-12 * np.maximum(np.abs(lo), np.abs(hi))
        nonfinite = ~np.isfinite(tolerance)
        failed |= nonfinite
        tolerance[nonfinite] = 0.0
        failed |= lo > hi + tolerance
        if failed.any():
            index = rows.start + int(np.argmax(failed))
            raise RuntimeError(f"TOPPRA forward pass failed at gridpoint {index}")


def _check_finite_constraints(a, b, inverse_cap):
    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.isfinite(inverse_cap).all()
    ):
        raise ValueError("path speed constraints must be finite")


def _projection_limits(bound, divisor, valid):
    # An upper bound beyond the finite squared-speed range is nonbinding.
    # Restrict this policy to division. A product or determinant overflow
    # would instead corrupt the denominator.
    with np.errstate(over="ignore"):
        np.divide(bound, divisor, out=bound, where=valid)
    bound[~valid] = np.inf
    return bound


def _velocity_projection_caps(a, b, inverse_cap):
    # For b > 0, combine -a*x - b*y <= 1 with inverse_cap*y <= 1.
    # Only a strictly positive divisor imposes an upper bound on x.
    divisor = a * (-inverse_cap)
    valid = (divisor > 0.0) & (b > 0.0)
    bound = b + inverse_cap
    return _projection_limits(bound, divisor, valid).min(axis=1, initial=np.inf)


def _within_block_caps(aa, bb, left, right):
    # Gather only distinct pairs. Even a discarded self-product can overflow.
    # All four selections own their buffers, so reuse them for the products,
    # determinant and bound without changing the arithmetic grouping.
    ai, aj = np.take(aa, left, axis=1), np.take(aa, right, axis=1)
    bi, bj = np.take(bb, left, axis=1), np.take(bb, right, axis=1)
    ai *= bj
    aj *= bi
    ai -= aj
    del aj
    np.abs(ai, out=ai)
    valid = (bi != 0.0) & (bj != 0.0) & (ai > 0.0)
    np.abs(bi, out=bi)
    np.abs(bj, out=bj)
    bi += bj
    del bj
    return _projection_limits(bi, ai, valid).min(axis=1, initial=np.inf)


def _cross_block_caps(ai, bi, aj, bj):
    # Match the two product buffers in the diagonal calculation, including
    # their rounding when a and b have different dtypes.
    shape = (ai.shape[0], ai.shape[1], aj.shape[1])
    determinant = np.empty(shape, dtype=ai.dtype)
    product = np.empty_like(determinant)
    np.multiply(ai[:, :, None], bj[:, None, :], out=determinant)
    np.multiply(bi[:, :, None], aj[:, None, :], out=product)
    determinant -= product
    del product
    np.abs(determinant, out=determinant)
    valid = (bi[:, :, None] != 0.0) & (bj[:, None, :] != 0.0) & (determinant > 0.0)
    bound = np.abs(bi[:, :, None]) + np.abs(bj[:, None, :])
    return _projection_limits(bound, determinant, valid).min(axis=(1, 2))


def _pair_projection_caps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Eliminate y from every distinct pair of symmetric strips.

    Each pair with nonzero b gives |a_i*b_j - b_i*a_j|*x <= |b_i| + |b_j|.
    The backward solve accounts for the strips with zero b.
    """
    count = a.shape[1]
    if count < 2:
        return np.full(len(a), np.inf, dtype=b.dtype)
    # Balance the strip blocks so a single trailing column does not force
    # an extra small rectangle for every interval. Each side is at most 128.
    max_width = 128
    target = max_width**2
    blocks = (count + max_width - 1) // max_width
    width = (count + blocks - 1) // blocks
    result = np.full(a.shape[0], np.inf, dtype=b.dtype)
    left, right = np.triu_indices(width, k=1)
    for start in range(0, count - 1, width):
        stop = min(start + width, count)
        size = stop - start
        if size < width:
            left, right = np.triu_indices(size, k=1)
        # Diagonal gathers and rectangular products use scratch in turn.
        # Allow for np.take making a contiguous copy of the input slice.
        largest = max(left.size + size, size * min(width, count - stop))
        chunk = min(4096, target // largest)
        for offset in range(0, a.shape[0], chunk):
            rows = slice(offset, offset + chunk)
            aa, bb = a[rows, start:stop], b[rows, start:stop]
            best = result[rows]
            np.minimum(best, _within_block_caps(aa, bb, left, right), out=best)

            # All pairs between disjoint blocks are distinct. Broadcast the
            # two slices directly, without any rectangular index arrays.
            for other in range(stop, count, width):
                columns = slice(other, min(other + width, count))
                cross = _cross_block_caps(aa, bb, a[rows, columns], b[rows, columns])
                np.minimum(best, cross, out=best)

    return result


def _projection_caps(
    a: np.ndarray, b: np.ndarray, inverse_cap: np.ndarray
) -> np.ndarray:
    """Project the strips and the independent y limit onto the x axis."""

    _check_finite_constraints(a, b, inverse_cap)
    count = a.shape[1]
    if count == 0:
        return np.full(len(a), np.inf)
    # For short, narrow problems a single pass over the pairs is cheaper
    # than building candidate masks. Wide problems can also contain many
    # exact difference strips, which have zero pair determinants.
    pairs = count * (count - 1) // 2
    use_screen = (
        a.dtype == np.float64
        and b.dtype == np.float64
        and count >= 6
        and (count >= 48 or len(a) * pairs > 1 << 14)
    )
    result = np.empty(len(a), dtype=b.dtype)
    for rows in _interval_blocks(len(a), count):
        aa, bb = a[rows], b[rows]
        # The solver already orients b toward positive y. Other equivalent
        # strip orientations give identical absolute determinants.
        if np.any(bb < 0.0):
            aa = np.where(bb < 0.0, -aa, aa)
            bb = np.abs(bb)
        best = _velocity_projection_caps(aa, bb, inverse_cap[rows, None])
        if use_screen:
            _tighten_projection(aa, bb, best)
        else:
            np.minimum(_pair_projection_caps(aa, bb), best, out=best)
        result[rows] = best
    return result.astype(float, copy=False)


def _tighten_projection(a, b, best):
    """Skip rows where the velocity bound already beats every strip pair."""

    # Guard both factors. Nonzero products and differences of distinct
    # rounded products stay in the normal float64 range.
    magnitude = np.abs(a)
    scale = np.maximum(magnitude, b).max(axis=1)
    guarded = scale <= 1e100
    if min(magnitude.min(), b.min()) < 1e-100:
        tiny = ((magnitude > 0.0) & (magnitude < 1e-100)) | ((b > 0.0) & (b < 1e-100))
        guarded &= ~tiny.any(axis=1)
    del magnitude
    # Adding b to a leaves every determinant unchanged. The inverse cap
    # is therefore at most max |a+b|, often small on a fine grid.
    with np.errstate(divide="ignore", under="ignore", over="ignore"):
        margin = _PROJECTION_ROUNDOFF * scale
        upper = np.max(np.abs(a + b), axis=1) + margin
        needed = ~(guarded & (upper < 1.0 / best))
    if not needed.any():
        return
    if a.shape[1] >= 48:
        # Exact difference strips give zero pair determinants even when
        # their coefficients are outside the screening range.
        needed &= ~np.all(a == -b, axis=1)
    direct = needed & ~guarded
    if direct.any():
        best[direct] = np.minimum(
            _pair_projection_caps(a[direct], b[direct]), best[direct]
        )
    refine = needed & guarded
    if refine.any():
        rows = slice(None) if refine.all() else refine
        best[rows] = _envelope_caps(a[rows], b[rows], best[rows])


def _envelope_caps(a, b, best):
    """Restrict exact elimination to pairs that can still tighten best.

    For x>0 set t=1/x. Each b>0 bounds -y/x between (a-t)/b and
    (a+t)/b. If a pair improves the current cap, one lower endpoint
    must reach the other upper endpoint at t=1/best. Decreasing t
    conservatively keeps ties and pairs affected by rounding.
    """

    row = np.arange(len(a))
    valid = b > 0.0
    dense = valid.all()

    def pair_cap(first, second):
        ai, bi = a[row, first], b[row, first]
        aj, bj = a[row, second], b[row, second]
        determinant = np.abs(ai * bj - bi * aj)
        mask = determinant > 0.0
        if not dense:
            mask &= (bi > 0.0) & (bj > 0.0)
        return np.divide(bi + bj, determinant, out=np.full(len(a), np.inf), where=mask)

    # Use the residual extremes on fine grids and the largest coefficients
    # when joint scales differ widely. Both proposals evaluate actual pairs.
    residual = a + b
    if not dense:
        residual[~valid] = 0.0
    best = np.minimum(best, pair_cap(residual.argmax(axis=1), residual.argmin(axis=1)))
    largest = np.abs(a).argmax(axis=1)
    scale = np.abs(a[row, largest])
    best = np.minimum(best, pair_cap(largest, b.argmax(axis=1)))

    # Any exact inverse pair cap is at most M=max|a|. The absolute error
    # in the two products and subtraction is bounded by 4 eps*M*(b_i+b_j),
    # even at a tie. Clipping t at 2*M keeps both endpoint numerators
    # within 3*M. Allow 128 eps*M for the determinant, sum, division,
    # reciprocal and rounded endpoints below. The search only improves
    # the proposal. The final candidate test does not require convergence.
    margin = _PROJECTION_ROUNDOFF * scale
    lower, upper = residual, np.empty_like(residual)
    for _ in range(6):
        with np.errstate(under="ignore", over="ignore", divide="ignore"):
            threshold = np.minimum(1.0 / best, 2.0 * scale) - margin
        np.subtract(a, threshold[:, None], out=lower)
        np.add(a, threshold[:, None], out=upper)
        if dense:
            lower /= b
            upper /= b
        else:
            np.divide(lower, b, out=lower, where=valid)
            np.divide(upper, b, out=upper, where=valid)
            lower[~valid] = -np.inf
            upper[~valid] = np.inf
        left = lower.argmax(axis=1)
        right = upper.argmin(axis=1)
        candidate = pair_cap(left, right)
        if not (candidate < best).any():
            break
        np.minimum(best, candidate, out=best)

    # A unique possible pair was already evaluated above. If one side has
    # few candidates, comparing those against all columns covers every pair.
    left_mask = lower >= upper[row, right, None]
    right_mask = upper <= lower[row, left, None]
    del residual, lower, upper
    left_count = left_mask.sum(axis=1)
    right_count = right_mask.sum(axis=1)
    ambiguous = np.maximum(left_count, right_count) > 1
    small = ambiguous & (np.minimum(left_count, right_count) <= 8)
    if small.any():
        selected = np.where((left_count <= right_count)[:, None], left_mask, right_mask)
        rows, columns = np.nonzero(small[:, None] & selected)
        for block in _interval_blocks(len(rows), a.shape[1]):
            indices, chosen = rows[block], columns[block]
            caps = _cross_block_caps(
                a[indices],
                b[indices],
                a[indices, chosen, None],
                b[indices, chosen, None],
            )
            np.minimum.at(best, indices, caps)
        ambiguous &= ~small
    if ambiguous.any():
        rows = slice(None) if ambiguous.all() else ambiguous
        keep = left_mask[rows] | right_mask[rows]
        caps = _distinct_pair_caps(a[rows], b[rows], keep)
        best[rows] = np.minimum(best[rows], caps)
    return best


def _distinct_pair_caps(a, b, keep):
    """Eliminate all remaining pairs after coalescing identical strips."""
    # Sort candidates first and merge exact duplicates only. They give the
    # same rounded determinant against every other column. Extra columns in
    # shorter rows are original strips and cannot lower the complete minimum.
    order = np.lexsort((b, a, ~keep), axis=1)
    a = np.take_along_axis(a, order, axis=1)
    b = np.take_along_axis(b, order, axis=1)
    keep = np.take_along_axis(keep, order, axis=1)
    keep[:, 1:] &= (a[:, 1:] != a[:, :-1]) | (b[:, 1:] != b[:, :-1])
    width = np.count_nonzero(keep, axis=1).max()
    del order
    if width == a.shape[1]:
        return _pair_projection_caps(a, b)
    order = np.argsort(~keep, axis=1)[:, :width]
    return _pair_projection_caps(
        np.take_along_axis(a, order, axis=1), np.take_along_axis(b, order, axis=1)
    )


@dataclass(frozen=True)
class ToppraResult:
    """Discrete path parametrization returned by :func:`retime_path`."""

    gridpoints: np.ndarray
    path_speeds: np.ndarray
    path_accelerations: np.ndarray
    times: np.ndarray
    duration: float

    def __post_init__(self) -> None:
        arrays = (
            "gridpoints",
            "path_speeds",
            "path_accelerations",
            "times",
        )
        for name in arrays:
            value = real_array(getattr(self, name), name=name, copy=True)
            if value.ndim != 1 or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite one-dimensional array")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        count = self.gridpoints.size
        if (
            count < 2
            or self.path_speeds.size != count
            or self.times.size != count
            or self.path_accelerations.size != count - 1
        ):
            raise ValueError("TOPPRA result arrays have inconsistent lengths")
        duration = finite_scalar(self.duration, "TOPPRA result duration")
        if duration < 0.0:
            raise ValueError("TOPPRA result duration must be finite and non-negative")
        object.__setattr__(self, "duration", duration)
        if (self.gridpoints[1:] <= self.gridpoints[:-1]).any():
            raise ValueError("TOPPRA result gridpoints must increase strictly")
        if self.path_speeds.min() < 0.0:
            raise ValueError("TOPPRA result path speeds must be non-negative")
        if abs(self.times[0]) > 1e-12 or (self.times[1:] <= self.times[:-1]).any():
            raise ValueError(
                "TOPPRA result times must start at zero and increase strictly"
            )
        last = float(self.times[-1])
        if abs(duration - last) > 1e-12 + 1e-12 * abs(last):
            raise ValueError("TOPPRA result duration must match its final time")

        # Keep the same error priority across blocks. Nonfinite dynamics
        # come first, then inconsistent speeds, then inconsistent times.
        dynamics_ok = timing_ok = True
        with np.errstate(over="ignore", invalid="ignore"):
            for rows in _interval_blocks(count - 1, 1):
                nodes = slice(rows.start, rows.stop + 1)
                grid = self.gridpoints[nodes]
                ds = grid[1:] - grid[:-1]
                speed = self.path_speeds[nodes]
                x = speed**2
                change = 2.0 * ds * self.path_accelerations[rows]
                # Near a stop x[i] and 2*ds*u cancel. Include both terms
                # as well as x[i+1] when scaling the residual.
                scale = np.maximum(x[:-1], x[1:])
                np.maximum(scale, np.abs(change), out=scale)
                if not isfinite(scale.max()):
                    raise ValueError("TOPPRA result path dynamics must be finite")
                residual = x[1:] - x[:-1]
                residual -= change
                del x, change
                if (np.abs(residual) > 1e-10 + 1e-8 * scale).any():
                    dynamics_ok = False
                del scale, residual

                times = self.times[nodes]
                distance = 0.5 * (speed[:-1] + speed[1:]) * (times[1:] - times[:-1])
                if (
                    not isfinite(distance.max())
                    or (np.abs(ds - distance) > 1e-12 + 1e-8 * distance).any()
                ):
                    timing_ok = False
                del distance
        if not dynamics_ok:
            raise ValueError("TOPPRA result violates interval path dynamics")
        if not timing_ok:
            raise ValueError("TOPPRA result timing is inconsistent with path speeds")


class ToppraTrajectory:
    """Reachability-based timing of a joint-space waypoint path.

    Waypoints are interpolated along normalized chord length.  ``gridpoints``
    can be supplied to densify the constraints independently from waypoints.
    Interval polynomial bounds are conservative; a finer grid can reduce this
    conservatism. Requested endpoint path speeds are preserved or rejected as
    infeasible, never changed by a subsequent time scaling.
    """

    def __init__(
        self,
        waypoints: Sequence[Sequence[float]],
        max_velocity: Sequence[float],
        max_acceleration: Sequence[float],
        *,
        start_path_velocity: float = 0.0,
        end_path_velocity: float = 0.0,
        gridpoints: Sequence[float] | None = None,
        grid_size: int = 200,
    ) -> None:
        points = real_array(waypoints, name="waypoints", copy=True)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 1:
            raise ValueError("waypoints must have shape (count >= 2, dof >= 1)")
        if not np.isfinite(points).all():
            raise ValueError("waypoints must be finite")
        self.waypoints = points
        self.waypoints.setflags(write=False)
        self.dof = points.shape[1]
        self.max_velocity = _positive_vector(max_velocity, self.dof, "max_velocity")
        self.max_acceleration = _positive_vector(
            max_acceleration, self.dof, "max_acceleration"
        )
        self.max_velocity.setflags(write=False)
        self.max_acceleration.setflags(write=False)
        start_path_velocity = finite_scalar(start_path_velocity, "start_path_velocity")
        end_path_velocity = finite_scalar(end_path_velocity, "end_path_velocity")
        if start_path_velocity < 0.0 or end_path_velocity < 0.0:
            raise ValueError("boundary path velocities must be finite and non-negative")

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            delta = np.diff(points, axis=0)
            lengths = np.linalg.norm(delta, axis=1)
        if not np.isfinite(delta).all():
            raise ValueError("waypoint differences must be finite")
        np.abs(delta, out=delta)
        span = delta[0] if len(delta) == 1 else delta.max(axis=0)
        moving = span > 0.0
        small = moving & (span < _SMALL_GEOMETRY)
        del span
        self._moving_axes = slice(None) if moving.all() else np.flatnonzero(moving)
        # Scattering samples back to their original columns pays off when
        # most joints are fixed. An affine spline already broadcasts one row.
        self._sparse_spline = (
            points.shape[0] > 2 and 4 * np.count_nonzero(moving) <= self.dof
        )
        if not np.isfinite(lengths).all():
            # Squaring large coordinates can overflow a representable norm.
            # Preserve the ordinary path and use scaled norms only when needed.
            scale = delta.max(axis=1)
            with np.errstate(over="ignore", under="ignore"):
                normalized = np.divide(
                    delta,
                    scale[:, None],
                    out=np.zeros_like(delta),
                    where=scale[:, None] > 0,
                )
                lengths = np.linalg.norm(normalized, axis=1) * scale
            del normalized, scale
        del delta
        if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
            raise ValueError(
                "consecutive waypoints must be distinct with finite chord lengths"
            )
        with np.errstate(over="ignore"):
            waypoint_s = np.concatenate(([0.0], np.cumsum(lengths)))
        if not np.isfinite(waypoint_s[-1]):
            # Only relative chord lengths enter the spline parameterization.
            waypoint_s = np.concatenate(([0.0], np.cumsum(lengths / np.max(lengths))))
        waypoint_s /= waypoint_s[-1]
        self._waypoint_s = waypoint_s
        # Scale tiny moving axes and their limits by the same exact power
        # of two. Keep the chord lengths in the caller's coordinate system.
        units = None
        values = points[:, self._moving_axes] if self._sparse_spline else points
        if small.any():
            units = np.where(small, _SMALL_COORDINATE_UNIT, 1.0)
            physical_limits = self.max_velocity, self.max_acceleration
            # A bound beyond the largest finite scaled derivative imposes
            # no further restriction on representable values.
            largest = np.finfo(float).max * units
            self.max_velocity = np.minimum(self.max_velocity, largest) / units
            self.max_acceleration = np.minimum(self.max_acceleration, largest) / units
            if self._sparse_spline:
                units = units[self._moving_axes]
            values = values / units
        self._path_model = _NaturalCubicPath(waypoint_s, values)
        del values, small

        if gridpoints is None:
            grid = _default_grid(waypoint_s, grid_size)
        else:
            grid = real_array(gridpoints, name="gridpoints").reshape(-1)
            if (
                grid.size < 2
                or not np.isfinite(grid).all()
                or abs(grid[0]) > 1e-12
                or abs(grid[-1] - 1.0) > 1e-12
                or np.any(np.diff(grid) <= 0.0)
                or np.any(grid[1:-1] < 0.0)
                or np.any(grid[1:-1] > 1.0)
            ):
                raise ValueError("gridpoints must increase strictly from 0 to 1")
            # Endpoint tolerance accepts representation error, not intervals
            # outside the path domain. Own the copy before canonicalizing it.
            grid = grid.copy()
            grid[0], grid[-1] = 0.0, 1.0
            # Prefer the exact spline knot to a custom point within rounding
            # distance. Never remove spline knots or merge genuine segments.
            insertion = np.searchsorted(waypoint_s, grid)
            left = waypoint_s[np.maximum(insertion - 1, 0)]
            right = waypoint_s[np.minimum(insertion, waypoint_s.size - 1)]
            distance = np.minimum(np.abs(grid - left), np.abs(grid - right))
            grid = np.unique(
                np.concatenate((grid[distance > _GRID_ROUNDOFF], waypoint_s))
            )
        self._grid = grid
        self._speed_scale = 1.0
        self._result = self._compute(start_path_velocity, end_path_velocity)
        # Sampling uses the validated grid and evaluates derivatives on demand.
        self._grid = self._result.gridpoints
        # At a stop the last fraction f of an interval covers f**2 * ds.
        # Below sqrt(eps), form the remaining distance directly.
        # Reserve the final quarter at most on a coarse grid.
        last_step = self.duration - float(self._result.times[-2])
        width = 1.0 - self._grid[-2]
        fraction = min(0.25, sqrt(_END_DISTANCE / width))
        self._tail_time = self.duration - last_step * fraction
        if width < _END_DISTANCE:
            # Clustered grids may have more than one node this close.
            # Stay on the final quarter of the last spline segment.
            span = min(_END_DISTANCE, 0.25 * (1.0 - waypoint_s[-2]))
            first = self._grid.searchsorted(1.0 - span, side="right")
            if first < len(self._grid) - 1:
                self._tail_time = float(self._result.times[first])
        coordinate_scale = self._path_model._coefficient_scale
        self._boundary_velocity = None
        scaled = (
            units is not None
            or coordinate_scale is not None
            or self._speed_scale != 1.0
        )
        if scaled and (start_path_velocity or end_path_velocity):
            # Avoid a round trip through solver units. Only these two
            # velocities need the original boundary derivatives.
            slope = self._path_model.evaluate(self._grid[[0, -1]], order=1)
            with np.errstate(under="ignore"):
                rates = self._result.path_speeds[[0, -1], None]
                limit = self.max_velocity if units is None else physical_limits[0]
                if self._sparse_spline:
                    limit = limit[self._moving_axes]
                if units is None:
                    self._boundary_velocity = _physical_derivative(
                        slope, rates, limit, 1
                    )
                else:
                    self._boundary_velocity = _physical_derivative(
                        slope, units, limit, 1, speed=rates
                    )
        if units is not None:
            self._path_model._restore_coordinates(units)
            self.max_velocity, self.max_acceleration = physical_limits
            self._sample_unit_factors = (None, None)
        elif coordinate_scale is not None:
            factors = []
            # Stationary columns have a unit coordinate scale. Include them
            # when choosing between direct and exponent-safe multiplication.
            factor = np.ones(self.dof)
            axes = self._moving_axes if self._sparse_spline else slice(None)
            factor[axes] = coordinate_scale
            for _ in range(2):
                with np.errstate(over="ignore", under="ignore"):
                    factor = factor * self._speed_scale
                safe = (np.isfinite(factor) & (factor >= np.finfo(float).tiny)).all()
                factors.append(factor[axes] if safe else None)
            self._sample_unit_factors = tuple(factors)

    @property
    def result(self) -> ToppraResult:
        """Validated immutable timing snapshot (read-only)."""

        return self._result

    @property
    def duration(self) -> float:
        return self.result.duration

    def _boundary_velocity_caps(
        self, q_s: np.ndarray, solver_velocity: np.ndarray
    ) -> np.ndarray:
        # Interior speeds are constrained by the interval caps below. Only
        # the requested endpoint speeds need a separate node check.
        magnitude = np.abs(q_s[[0, -1]])
        moving = magnitude > 1e-12
        ratios = np.full_like(magnitude, np.inf)
        # A loose velocity limit may exceed the representable range before
        # or after squaring. It imposes no restriction on a finite speed.
        with np.errstate(over="ignore"):
            if self._normalized_acceleration_constraints:
                np.divide(
                    self.max_velocity[self._moving_axes],
                    magnitude,
                    out=ratios,
                    where=moving,
                )
                ratios /= self._speed_scale
            else:
                np.divide(solver_velocity, magnitude, out=ratios, where=moving)
                overflowed = moving & np.isinf(solver_velocity)
                if np.any(overflowed):
                    physical_limits = np.broadcast_to(
                        self.max_velocity[self._moving_axes], magnitude.shape
                    )
                    ratios[overflowed] = _scale_units(
                        physical_limits[overflowed],
                        1.0,
                        self._speed_scale,
                        -1,
                        divisors=(magnitude[overflowed],),
                    )
            return np.min(ratios, axis=1) ** 2

    def _bernstein_controls(self, q_s, q_ss, ds, *, acceleration_out=None):
        # All spline knots are in the grid. On each interval q_s is quadratic
        # and q_ss is linear. A straight path has one constant derivative and
        # zero curvature, so all three acceleration strips coincide.
        if self.waypoints.shape[0] == 2:
            derivative = q_s[:1, None, :].copy()
            return derivative, np.zeros_like(derivative), np.zeros_like(derivative)
        # The three control buffers are owned by the solver and can be
        # normalized and reshaped in place after the speed unit is known.
        derivative = np.empty((len(ds), 3, q_s.shape[1]))
        if acceleration_out is None:
            second_x = np.empty_like(derivative)
            second_y = np.empty_like(derivative)
        else:
            second_x, second_y = acceleration_out
        derivative[:, 0] = q_s[:-1]
        np.multiply(0.5 * ds, q_ss[:-1], out=derivative[:, 1])
        derivative[:, 1] += q_s[:-1]
        derivative[:, 2] = q_s[1:]
        second_x[:, 0] = q_ss[:-1]
        np.multiply(0.5, q_ss[1:], out=second_x[:, 1])
        second_x[:, 2] = 0.0
        second_y[:, 0] = 0.0
        np.multiply(0.5, q_ss[:-1], out=second_y[:, 1])
        second_y[:, 2] = q_ss[1:]
        return derivative, second_x, second_y

    def _linear_strip(self, derivative, twice_ds, limits, *, coordinate_scale=None):
        """Return the tightest coefficient of |x - y| on each affine interval.

        Limits are in solver units unless a coordinate scale is supplied.
        In that case combine all physical units before restoring the exponent.
        """

        slopes = np.abs(derivative.ravel())
        overflowed = np.isinf(limits)
        restore = overflowed.any()
        if coordinate_scale is None and not restore and slopes.size > 1:
            # Both divisions are monotone, including in rounded arithmetic.
            # In increasing limit order only a new maximum slope can bind.
            order = np.lexsort((-slopes, limits))
            peaks = np.maximum.accumulate(slopes[order])
            keep = np.empty_like(peaks, dtype=bool)
            keep[0] = True
            keep[1:] = peaks[1:] > peaks[:-1]
            slopes, limits = peaks[keep], limits[order[keep]]

        # Keep the original division order for nearly tied joint limits.
        # Different intervals can select different joints after rounding.
        if coordinate_scale is None and not restore and slopes.size == 1:
            return (slopes / twice_ds) / limits
        if restore:
            physical = self.max_acceleration[self._moving_axes][overflowed]
            limits = np.where(overflowed, 1.0, limits)
        result = np.empty_like(twice_ds)
        for rows in _interval_blocks(len(twice_ds), slopes.size):
            if coordinate_scale is not None:
                coefficients = _scale_units(
                    slopes,
                    coordinate_scale,
                    self._speed_scale,
                    2,
                    divisors=(limits, twice_ds[rows]),
                )
            else:
                coefficients = slopes / twice_ds[rows]
                coefficients /= limits
                if restore:
                    coefficients[..., overflowed] = _scale_units(
                        coefficients[..., overflowed],
                        1.0,
                        self._speed_scale,
                        2,
                        divisors=(physical,),
                    )
            np.max(coefficients, axis=-1, keepdims=True, out=result[rows])
        return result

    def _unscaled_curve_constraints(self, q_s, q_ss, ds, velocity, acceleration):
        """Stream controls when bounds prove the speed unit will stay at one."""
        # The largest first derivative at a node bounds the velocity
        # scale from below. Since ds <= 1, bounding the middle control
        # by |q_s| + |q_ss| / 2 covers all three controls. The narrowest
        # interval then gives an upper bound on the acceleration terms.
        first = max(float(q_s.max()), -float(q_s.min()))
        second = max(float(q_ss.max()), -float(q_ss.min()))
        slope_bound = first + 0.5 * second
        acceleration_bound = second + slope_bound / (2.0 * float(ds.min()))
        acceleration_scale = float(np.sqrt(acceleration_bound)) / float(
            np.sqrt(acceleration.min())
        )
        if (
            first / float(velocity.max()) < 1e-60
            or slope_bound / float(velocity.min()) > 1e60
            or acceleration_scale > 1e60
        ):
            return None
        self._normalized_acceleration_constraints = False
        count, width = len(ds), q_s.shape[1]
        a = np.empty((count, 3, width))
        b = np.empty_like(a)
        inverse_cap = np.empty(count)
        # Only the two acceleration matrices survive each block. Budget
        # both the derivative and its width-scaled copy as scratch.
        for rows in _interval_blocks(count, 2 * width):
            nodes = slice(rows.start, rows.stop + 1)
            derivative, left, right = self._bernstein_controls(
                q_s[nodes], q_ss[nodes], ds[rows], acceleration_out=(a[rows], b[rows])
            )
            common = derivative / (2.0 * ds[rows, None])
            left -= common
            right += common
            del common
            left /= acceleration
            right /= acceleration
            derivative /= velocity
            inverse_cap[rows] = self._inverse_velocity_caps(derivative)
            self._orient_strips(left, right, derivative)
            del derivative
        inverse_cap[inverse_cap <= _MIN_INVERSE_CAP] = 0.0
        caps = self._boundary_velocity_caps(q_s, velocity)
        return a.reshape(count, -1), b.reshape(count, -1), inverse_cap, caps

    def _interval_coefficients(
        self, q_s: np.ndarray, q_ss: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Compact splines already contain only moving axes. On full
        # splines, gather those columns before forming interval controls.
        axes = self._moving_axes
        linear = self.waypoints.shape[0] == 2
        rows = slice(1) if linear else slice(None)
        columns = slice(None) if self._sparse_spline else axes
        q_s, q_ss = q_s[rows, columns], q_ss[rows, columns]
        max_velocity = self.max_velocity[axes]
        max_acceleration = self.max_acceleration[axes]
        ds = np.diff(self._grid)[:, None]
        # Keep the original choice of units, including stationary limits.
        largest_velocity = float(np.max(self.max_velocity))
        largest_acceleration = float(np.max(self.max_acceleration))
        self._near_range_limit = (
            max(largest_velocity, largest_acceleration) >= (1.0 - 1e-8) * _MAX_FLOAT
        )
        unit_scale = max(largest_velocity, float(np.sqrt(largest_acceleration)))
        ordinary_units = 1e-60 <= unit_scale <= 1e60
        if not linear and ordinary_units:
            direct = self._unscaled_curve_constraints(
                q_s, q_ss, ds, max_velocity, max_acceleration
            )
            if direct is not None:
                return direct
        with np.errstate(over="ignore", invalid="ignore"):
            # A conservative control value can overflow even when the
            # physical derivative stays finite. Keep the range-safe fallback.
            derivative, acceleration_x, acceleration_y = self._bernstein_controls(
                q_s, q_ss, ds
            )
            # On a line the smallest interval gives the largest coefficient
            # on every axis. It suffices for detecting overflow and choosing
            # the speed unit. Form the actual strips after normalization.
            twice_ds = 2.0 * ds[:, None]
            widths = np.min(twice_ds, keepdims=True) if linear else twice_ds
            for rows in _interval_blocks(len(derivative), q_s.shape[1]):
                common = derivative[rows] / widths[rows]
                acceleration_x[rows] -= common
                acceleration_y[rows] += common
                del common
        self._normalized_acceleration_constraints = not (
            np.isfinite(acceleration_x).all() and np.isfinite(acceleration_y).all()
        )
        if self._normalized_acceleration_constraints:
            # Dividing by a short interval can overflow before a large joint
            # acceleration limit restores range. Form those ratios first.
            del derivative, acceleration_x, acceleration_y
            with np.errstate(over="ignore", invalid="ignore"):
                derivative, acceleration_x, acceleration_y = self._bernstein_controls(
                    q_s, q_ss, ds
                )
                common = derivative / max_acceleration
                if linear:
                    # Division by the positive width preserves order.
                    acceleration_y = np.max(np.abs(common)) / twice_ds
                    acceleration_x = -acceleration_y
                else:
                    common /= twice_ds
                    acceleration_x /= max_acceleration
                    acceleration_x -= common
                    acceleration_y /= max_acceleration
                    acceleration_y += common
                del common
            if not (
                np.isfinite(acceleration_x).all() and np.isfinite(acceleration_y).all()
            ):
                del derivative, acceleration_x, acceleration_y
                return self._range_safe_interval_coefficients(ds)
        with np.errstate(over="ignore", under="ignore"):
            # Positive, joint-specific limits preserve the maximum over the
            # grid. Reduce each joint before the divisions and square roots.
            velocity_scale = np.max(_axis_magnitudes(derivative) / max_velocity)
            acceleration_scale = np.sqrt(
                np.maximum(
                    _axis_magnitudes(acceleration_x), _axis_magnitudes(acceleration_y)
                )
            )
            if not self._normalized_acceleration_constraints:
                acceleration_scale = acceleration_scale / np.sqrt(max_acceleration)
            acceleration_scale = np.max(acceleration_scale)
        inverse_speed_scale = max(velocity_scale, acceleration_scale)
        solver_velocity = max_velocity
        solver_acceleration = max_acceleration
        if not ordinary_units or not 1e-60 <= inverse_speed_scale <= 1e60:
            # A change of speed units keeps elimination products near one.
            # Normalize limits before division rather than rescaling already
            # overflowing/underflowing half-plane coefficients.
            self._speed_scale = 1.0 / inverse_speed_scale
            if not np.isfinite(self._speed_scale) or self._speed_scale <= 0.0:
                raise ValueError("path speed scale is not representable")
            with np.errstate(over="ignore", under="ignore"):
                solver_velocity = max_velocity / self._speed_scale
                solver_acceleration = (
                    max_acceleration / self._speed_scale
                ) / self._speed_scale
            # The selected scale bounds every nonzero geometry coefficient.
            # A normalized limit can underflow only for an inactive axis;
            # give its zero numerators a safe denominator.
            solver_velocity = np.where(solver_velocity > 0.0, solver_velocity, 1.0)
            solver_acceleration = np.where(
                solver_acceleration > 0.0, solver_acceleration, 1.0
            )
        if linear and not self._normalized_acceleration_constraints:
            acceleration_y = self._linear_strip(
                derivative, twice_ds, solver_acceleration
            )
            acceleration_x = -acceleration_y
        elif self._normalized_acceleration_constraints:
            for block in (acceleration_x, acceleration_y):
                block *= self._speed_scale
                block *= self._speed_scale
        else:
            overflowed = np.isinf(solver_acceleration)
            denominator = np.where(overflowed, 1.0, solver_acceleration)
            acceleration_x /= denominator
            acceleration_y /= denominator
            if np.any(overflowed):
                # A large normalized limit is still finite as a ratio to a
                # large geometric coefficient. Combine their exponents;
                # dividing by an overflowing limit would drop the constraint.
                for block in (acceleration_x, acceleration_y):
                    block[..., overflowed] = _scale_units(
                        block[..., overflowed],
                        1.0,
                        self._speed_scale,
                        2,
                        divisors=(max_acceleration[overflowed],),
                    )

        # Bound |q_s| at both endpoints and its quadratic extremum. Applying
        # the resulting velocity cap independently to x and y also bounds
        # their linear interpolation. Independent caps avoid artificial stops
        # caused by maximizing x against a coupled velocity constraint on y.
        if self._normalized_acceleration_constraints:
            derivative /= max_velocity
            derivative *= self._speed_scale
        else:
            overflowed = np.isinf(solver_velocity)
            derivative /= np.where(overflowed, 1.0, solver_velocity)
            if np.any(overflowed):
                derivative[..., overflowed] = _scale_units(
                    derivative[..., overflowed],
                    1.0,
                    self._speed_scale,
                    1,
                    divisors=(max_velocity[overflowed],),
                )
        a, b, inverse_cap = self._assemble_constraints(
            acceleration_x, acceleration_y, derivative
        )
        return a, b, inverse_cap, self._boundary_velocity_caps(q_s, solver_velocity)

    def _range_safe_interval_coefficients(
        self, ds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Choose a binary speed unit from conservative logarithmic bounds.
        # Form each normalized term with its complete scale/limit/interval
        # ratio, even when the corresponding physical coefficient overflows.
        linear = self.waypoints.shape[0] == 2
        grid = self._waypoint_s if linear else self._grid
        _, first, second = self._path_model._evaluate(grid)
        axes = self._moving_axes
        max_velocity = self.max_velocity[axes]
        max_acceleration = self.max_acceleration[axes]
        coordinate = self._path_model._coefficient_scale
        columns = slice(None) if self._sparse_spline else axes
        coordinate = 1.0 if coordinate is None else coordinate[columns]
        derivative, second_x, second_y = self._bernstein_controls(
            first[:, columns], second[:, columns], ds
        )
        twice_ds = 2.0 * ds[:, None]
        with np.errstate(divide="ignore"):
            coordinate_log = np.log2(coordinate)
            derivative_log = np.log2(np.abs(derivative))
            second_log = np.log2(np.maximum(np.abs(second_x), np.abs(second_y)))
            acceleration_log = (
                np.logaddexp2(
                    second_log,
                    derivative_log - np.log2(twice_ds.min() if linear else twice_ds),
                )
                + coordinate_log
                - np.log2(max_acceleration)
            )
            velocity_log = derivative_log + coordinate_log - np.log2(max_velocity)
        inverse_log = max(
            float(np.max(velocity_log)), 0.5 * float(np.max(acceleration_log))
        )
        exponent = -int(np.ceil(inverse_log)) if np.isfinite(inverse_log) else 1024
        if exponent < -1074 or exponent > 1023:
            raise ValueError("path speed scale is not representable")
        self._speed_scale = float(np.ldexp(1.0, exponent))
        self._normalized_acceleration_constraints = True
        if linear:
            acceleration_y = self._linear_strip(
                derivative, twice_ds, max_acceleration, coordinate_scale=coordinate
            )
            acceleration_x = -acceleration_y
        else:
            common = _scale_units(
                derivative,
                coordinate,
                self._speed_scale,
                2,
                divisors=(max_acceleration, twice_ds),
            )
            acceleration_x = (
                _scale_units(
                    second_x,
                    coordinate,
                    self._speed_scale,
                    2,
                    divisors=(max_acceleration,),
                )
                - common
            )
            acceleration_y = (
                _scale_units(
                    second_y,
                    coordinate,
                    self._speed_scale,
                    2,
                    divisors=(max_acceleration,),
                )
                + common
            )
        normalized_velocity = _scale_units(
            derivative, coordinate, self._speed_scale, 1, divisors=(max_velocity,)
        )
        endpoints = normalized_velocity[[0, -1], [0, -1]]
        inverse = np.max(endpoints**2, axis=1)
        boundary_caps = np.divide(
            1.0,
            inverse,
            out=np.full_like(inverse, np.inf),
            where=inverse > _MIN_INVERSE_CAP,
        )
        a, b, inverse_cap = self._assemble_constraints(
            acceleration_x, acceleration_y, normalized_velocity
        )
        return a, b, inverse_cap, boundary_caps

    @staticmethod
    def _inverse_velocity_caps(normalized_velocity: np.ndarray) -> np.ndarray:
        if normalized_velocity.shape[1] == 1:
            return np.max(normalized_velocity[:, 0] ** 2, axis=1)
        p0, p1, p2 = normalized_velocity.swapaxes(0, 1)
        peak = np.abs(p0)
        np.maximum(peak, np.abs(p2), out=peak)
        maximum = peak.max(axis=1)
        del peak
        quadratic = p0 - 2.0 * p1 + p2
        # A nonrepresentable extremum parameter is outside this interval.
        # A zero quadratic coefficient already leaves zero in the output.
        with np.errstate(over="ignore"):
            ratio = np.divide(p0 - p1, quadratic, out=quadratic, where=quadratic != 0.0)
        del quadratic
        # Only stationary points strictly inside an interval can improve
        # its endpoint bound. Multiple joints may contribute to the same row.
        rows, joints = np.nonzero((ratio > 0.0) & (ratio < 1.0))
        if rows.size:
            u = ratio[rows, joints]
            v = 1.0 - u
            extremum = (
                v**2 * p0[rows, joints]
                + 2.0 * v * u * p1[rows, joints]
                + u**2 * p2[rows, joints]
            )
            np.maximum.at(maximum, rows, np.abs(extremum))
        return maximum**2

    def _assemble_constraints(
        self,
        acceleration_x: np.ndarray,
        acceleration_y: np.ndarray,
        normalized_velocity: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Store one |a*x + b*y| <= 1 strip per control and joint.

        The squared speeds also satisfy inverse_cap * max(x, y) <= 1.
        Orient each strip toward positive b, or positive a when b is zero,
        so each solver pass knows which side limits its next step.
        """
        inverse_cap = np.empty(len(normalized_velocity))
        for rows in _interval_blocks(len(inverse_cap), normalized_velocity.shape[2]):
            inverse_cap[rows] = self._inverse_velocity_caps(normalized_velocity[rows])
        # A redundant bound at four times the largest physical squared
        # speed keeps the backward pass bounded and avoids projecting
        # against subnormal limits. Use it only if its reciprocal and
        # the square of that reciprocal stay normal.
        if self._speed_scale >= _MIN_CAP_SCALE:
            floor = (0.5 * self._speed_scale / _MAX_PATH_SPEED) ** 2
            np.maximum(inverse_cap, floor, out=inverse_cap)
        else:
            inverse_cap[inverse_cap <= _MIN_INVERSE_CAP] = 0.0
        count = acceleration_x.shape[0]
        a = acceleration_x.reshape(count, -1)
        b = acceleration_y.reshape(count, -1)
        if self.waypoints.shape[0] == 2:
            # The tightest difference strip is already oriented.
            return a, b, inverse_cap
        # The velocity controls are no longer needed. Reuse their storage
        # for the sign change instead of allocating another strip matrix.
        self._orient_strips(a, b, normalized_velocity.reshape(count, -1))
        return a, b, inverse_cap

    @staticmethod
    def _orient_strips(a, b, scratch):
        """Orient each strip toward positive b, or positive a if b is zero."""
        np.copysign(1.0, b, out=scratch)
        a *= scratch
        np.abs(a, where=b == 0.0, out=a)
        np.abs(b, out=b)

    def _grid_derivatives(self):
        # A two-waypoint spline is affine in each coordinate. Its extrema
        # occur at the endpoints and both derivatives are constant.
        grid = self._grid
        linear = self.waypoints.shape[0] == 2
        with np.errstate(over="ignore", invalid="ignore"):
            path, q_s, q_ss = self._path_model.evaluate_all(
                grid[[0, -1]] if linear else grid
            )
        if not all(np.isfinite(value).all() for value in (path, q_s, q_ss)):
            raise ValueError("physical spline positions and derivatives must be finite")
        # Sampling evaluates the spline directly. Release these grid positions
        # before allocating the timing constraints, retaining only derivatives.
        del path
        if linear:
            shape = (grid.size, self.dof)
            q_s = np.broadcast_to(q_s[0], shape)
            q_ss = np.broadcast_to(q_ss[0], shape)
        return q_s, q_ss

    def _compute(self, start_velocity: float, end_velocity: float) -> ToppraResult:
        derivatives = self._grid_derivatives()
        # A very loose bound can yield a ratio below the float range.
        # Even the largest finite squared speed cannot make it binding.
        with np.errstate(under="ignore"):
            a, b, inverse_cap, boundary_caps = self._interval_coefficients(*derivatives)
        with np.errstate(over="ignore", under="ignore"):
            normalized_start = start_velocity / self._speed_scale
            normalized_end = end_velocity / self._speed_scale
            if normalized_start > _MAX_PATH_SPEED or normalized_end > _MAX_PATH_SPEED:
                raise ValueError("boundary path velocity is not representable")
            start_x, end_x = normalized_start**2, normalized_end**2
        if (start_velocity > 0.0 and start_x == 0.0) or (
            end_velocity > 0.0 and end_x == 0.0
        ):
            raise ValueError("boundary path velocity is not representable")
        start_cap, end_cap = boundary_caps
        if start_x - start_cap > 1e-10 * max(
            start_x, start_cap
        ) or end_x - end_cap > 1e-10 * max(end_x, end_cap):
            raise ValueError("boundary path velocity violates joint velocity limits")
        ds = np.diff(self._grid)
        if self.waypoints.shape[0] == 2:
            x, change = self._solve_linear(
                a, b, inverse_cap, (start_x, end_x), (start_velocity, end_velocity)
            )
            del a, b
        else:
            # Narrow intervals always need a physical check. Otherwise
            # release the derivatives before the projection and evaluate
            # them again only if the solver detects cancellation.
            narrow = np.flatnonzero(ds < 1e-7)
            if not narrow.size:
                derivatives = None
            x = _velocity_profile(a, b, inverse_cap, start_x, end_x)
            if x is None:
                keep = _limiting_strips(a, b, inverse_cap)
                if keep is not None and keep.size:
                    a = a.take(keep, axis=1)
                    b = b.take(keep, axis=1)
                elif keep is not None:
                    # Retain the velocity bounds for the full feasibility
                    # check at a prescribed moving boundary.
                    a = b = np.zeros((len(a), 1))
                projected = _projection_caps(a, b, inverse_cap)
                # Individual bounds may exceed the finite speed range, and
                # a tolerance on a subnormal squared speed can round to zero.
                # Check the actual interval products separately below.
                with np.errstate(over="ignore", under="ignore"):
                    x = self._solve_intervals(
                        a, b, inverse_cap, projected, start_x, end_x
                    )
                del projected
            # Products below the float range cannot restrict a unit strip.
            with np.errstate(under="ignore"):
                conditioned = self._validate_speed_profile(a, b, inverse_cap, x)
            # Only the velocity cap is needed for any physical-unit repair.
            del a, b
            # A nearby stationary derivative can hide cancellation even when
            # the half-plane products themselves stay small.
            if narrow.size:
                conditioned = np.union1d(conditioned, narrow)
            if conditioned.size:
                if derivatives is None:
                    derivatives = self._grid_derivatives()
                x = self._repair_roundoff_profile(
                    inverse_cap, x, conditioned, derivatives
                )
            change = np.diff(x)
        speeds = np.maximum(x, 0.0, out=x)
        np.sqrt(speeds, out=speeds)
        # A subnormal squared speed can lose significant digits on the
        # round trip through x. Both boundaries are prescribed exactly.
        speeds[0], speeds[-1] = normalized_start, normalized_end
        return self._timing(ds, speeds, change, start_velocity, end_velocity)

    def _timing(
        self,
        ds: np.ndarray,
        speeds: np.ndarray,
        change: np.ndarray,
        start_velocity: float,
        end_velocity: float,
    ) -> ToppraResult:
        """Integrate the squared-speed changes and restore physical units."""
        denominators = speeds[:-1] + speeds[1:]
        slowest = denominators.min()
        if slowest <= 0.0:
            raise ValueError(
                "path contains an interval with zero reachable speed; "
                "refine gridpoints or increase grid_size"
            )
        # The timing snapshot rejects nonfinite times, whether one
        # interval or their cumulative duration exceeds the float range.
        with np.errstate(over="ignore"):
            dt = (2.0 * ds / denominators) / self._speed_scale
            times = np.concatenate(([0.0], np.cumsum(dt)))

        self._slow_steps = None
        unit = self._speed_scale
        if slowest < _MIN_SPEED_SUM:
            # Squaring the requested speeds may have lost almost every
            # bit of their difference. Recover the slope from the actual
            # endpoint speeds in a local unit, leaving other steps intact.
            slow = denominators < _MIN_SPEED_SUM
            self._slow_steps = slow
            if ds.size == 1:
                delta = (end_velocity - start_velocity) / float(self._speed_scale)
            else:
                delta = np.diff(speeds)[slow]
            delta = delta * _SLOW_SPEED_FACTOR
            total = denominators[slow] * _SLOW_SPEED_FACTOR
            change[slow] = delta * total
            unit = np.where(slow, unit / _SLOW_SPEED_FACTOR, unit)

        u = np.divide(change, 2.0 * ds, out=change)
        # A subnormal physical acceleration may round to zero. Sampling
        # retains the scaled value until after applying joint derivatives.
        with np.errstate(under="ignore"):
            if self._speed_scale != 1.0 or self._slow_steps is not None:
                self._normalized_speeds = speeds
                self._normalized_u = u
                with np.errstate(over="ignore"):
                    speeds = speeds * self._speed_scale
                    u = _physical_derivative(u * unit, unit, _MAX_FLOAT, 2)
                speeds[0], speeds[-1] = start_velocity, end_velocity
                # Only round interior knots. Both boundaries are prescribed.
                peak = speeds.max()
                if _MAX_PATH_SPEED < peak <= _MAX_PATH_SPEED * (1.0 + 1e-10):
                    np.minimum(speeds[1:-1], _MAX_PATH_SPEED, out=speeds[1:-1])
            return ToppraResult(self._grid, speeds, u, times, float(times[-1]))

    def _solve_linear(
        self,
        a: np.ndarray,
        b: np.ndarray,
        inverse_cap: np.ndarray,
        boundary_x: tuple[float, float],
        boundary: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the straight-path envelope and its squared-speed changes."""
        _check_finite_constraints(a, b, inverse_cap)
        start_x, end_x = boundary_x
        if float(inverse_cap[0]) * float(max(boundary_x)) > 1.0 + 1e-10:
            raise ValueError("boundary path velocity violates joint velocity limits")

        # Each strip bounds |x[i+1] - x[i]| by ds / beta, with a common
        # beta on the whole line. Form the difference of endpoint speeds
        # before unit conversion, so adjacent floats remain distinct.
        unit = float(self._speed_scale)
        start, end = boundary
        delta = (end - start) / unit
        total = start / unit + end / unit
        beta = float(b[0, 0]) * float(self._grid[1])
        offset = (beta * delta) * total
        if abs(offset) > 1.0 + 1e-10:
            raise ValueError("start velocity cannot reach the requested end velocity")
        if len(b) == 1:
            return np.array(boundary_x), np.array([delta * total])

        # Cumulative budgets from both ends give the reachable envelope.
        cap = 1.0 / inverse_cap[0] if inverse_cap[0] > 0.0 else np.inf
        increments = np.maximum(b[:, 0], inverse_cap[0])
        with np.errstate(over="ignore", divide="ignore"):
            # An unbounded increment imposes no restriction. Intersect
            # the two ramps with the velocity cap at each interior node.
            np.reciprocal(increments, out=increments)
            x = np.empty(len(b) + 1)
            forward = start_x + np.cumsum(increments[:-1])
            backward = end_x + np.cumsum(increments[:0:-1])
            np.minimum(backward, cap, out=backward)
            np.minimum(forward, backward[::-1], out=x[1:-1])
            del forward, backward
        x[0], x[-1] = start_x, end_x
        with np.errstate(under="ignore"):
            conditioned = self._validate_speed_profile(a, b, inverse_cap, x)
        change = np.subtract(x[1:], x[:-1], out=increments)
        if conditioned.size and beta > 0.0:
            change[conditioned] = self._linear_changes(
                conditioned, beta, offset, float(cap), max(boundary)
            )
        return x, change

    def _linear_changes(self, rows, beta, offset, cap, speed):
        """Integrate each ramp where differencing rounded speeds loses accuracy."""
        # The rising and falling lines have slopes +/- 1/beta in squared
        # speed. They cross at (1 + offset)/2 unless the velocity cap
        # truncates them first. Compute the distance from each endpoint.
        offset = min(1.0, max(-1.0, offset))
        unit = float(self._speed_scale)
        high = (speed / unit) ** 2
        room = max(0.0, cap - high) * beta
        # Above this product, even accelerating along the whole path
        # changes the squared speed by less than 1e-5 of its base.
        if high * beta > 1e5 and cap <= high * (1.0 + 1e-5):
            # Even a sub-ulp gap to the velocity cap can change the
            # entire ramp. Only ratios tied after division can be limiting.
            from fractions import Fraction

            slopes = np.abs(self._path_model.b[0, self._moving_axes])
            limits = self.max_velocity[self._moving_axes]
            with np.errstate(over="ignore", under="ignore"):
                rates = limits / slopes
            closest = float(rates.min())
            tied = rates == closest
            exact = min(
                Fraction(float(limit)) / Fraction(float(slope))
                for limit, slope in zip(limits[tied], slopes[tied])
            )
            gap = float((exact - Fraction(speed)) / Fraction(unit))
            room = max(0.0, gap) * beta * (closest / unit + speed / unit)
        rise = min(0.5 * (1.0 + offset), room + max(0.0, offset))
        fall = min(0.5 * (1.0 - offset), room + max(0.0, -offset))
        left, right = self._grid[rows], self._grid[rows + 1]
        width = right - left
        before = np.clip(rise - left, 0.0, width)
        # Measure a short braking ramp from the end to retain its length.
        braking = fall - (1.0 - right) if fall <= 0.5 else right - (1.0 - fall)
        after = np.clip(braking, 0.0, width)
        return (before - after) / beta

    @staticmethod
    def _validate_speed_profile(
        a: np.ndarray, b: np.ndarray, inverse_cap: np.ndarray, x: np.ndarray
    ) -> np.ndarray:
        """Check interval limits and return rows needing a physical-unit check."""
        speed = inverse_cap * np.maximum(x[:-1], x[1:])
        peak = np.max(speed, initial=0.0)
        if not isfinite(peak) or peak - 1.0 > 1e-10 * max(1.0, peak):
            raise RuntimeError("TOPPRA forward pass violates interval constraints")
        conditioned = []
        violated = None
        for rows in _interval_blocks(len(a), a.shape[1]):
            left = a[rows] * x[:-1][rows, None]
            right = b[rows] * x[1:][rows, None]
            # Every strip allows at least 1e-10 of residual. If both terms
            # stay below 1e5 the scaled tolerance cannot exceed 1e-5, so
            # no row in this block needs a physical-unit check either.
            if (
                left.dtype == right.dtype == np.float64
                and np.abs(left).max() < 1e5
                and np.abs(right).max() < 1e5
            ):
                magnitude = left + right
                np.abs(magnitude, out=magnitude)
                within = magnitude.max() - 1.0 <= 1e-10
                del magnitude
                if within:
                    continue
            tolerance = 1e-10 * np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
            largest = np.max(tolerance, initial=0.0)
            if not isfinite(largest):
                raise RuntimeError("TOPPRA forward pass violates interval constraints")
            residual = np.abs(left + right) - 1.0
            failures = residual > tolerance
            if failures.any():
                if violated is None:
                    violated = []
                violated.append(rows.start + np.flatnonzero(np.any(failures, axis=1)))
            # Below this product scale, rounding has ample headroom against
            # the physical acceleration check's 1e-8 tolerance.
            if largest > 1e-5:
                conditioned.append(
                    rows.start + np.flatnonzero(np.any(tolerance > 1e-5, axis=1))
                )
            del residual, tolerance, failures
        result = np.concatenate(conditioned) if conditioned else np.empty(0, dtype=int)
        if violated is not None:
            if result.size == 0:
                raise RuntimeError("TOPPRA forward pass violates interval constraints")
            # Cancellation can affect the reachable envelope outside the
            # ill-conditioned interval itself. Every failed acceleration row
            # must enter physical verification; velocity caps were checked
            # above and ordinary paths retain the original invariant.
            result = np.union1d(result, np.concatenate(violated))
        return result

    def _acceleration_bounds(
        self,
        x: np.ndarray,
        intervals: np.ndarray,
        derivatives: tuple[np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """Bound physical acceleration without subtracting large LP products."""
        q_s, q_ss = derivatives
        limits = self.max_acceleration
        if self._sparse_spline:
            limits = limits[self._moving_axes]
        widths = np.diff(self._grid)
        result = np.empty(intervals.size)
        chunk = max(1, (1 << 13) // q_s.shape[1])
        for begin in range(0, intervals.size, chunk):
            index = intervals[begin : begin + chunk]
            ds = widths[index, None]
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                first, last, second_first, second_last = (
                    _scale_units(
                        block,
                        1.0,
                        self._speed_scale,
                        2,
                        divisors=(limits,),
                    )
                    for block in (
                        q_s[index],
                        q_s[index + 1],
                        q_ss[index],
                        q_ss[index + 1],
                    )
                )
                initial = np.sqrt(x[index])[:, None] ** 2
                u = ((x[index + 1] - x[index]) / (2.0 * ds[:, 0]))[:, None]
                final = initial + 2.0 * ds * u
                middle_correction = 0.5 * ds * second_first
                middle = first + middle_correction
                left_curvature = second_first * initial
                right_curvature = second_last * final
                cross_left = second_last * initial
                cross_right = second_first * final
                first_u, last_u = first * u, last * u
                g0 = left_curvature + first_u
                g1 = 0.5 * (cross_left + cross_right) + middle * u
                g2 = right_curvature + last_u
                # Include cancellation, unit restoration and integration errors
                # in the certificate; a rounded zero alone is not a safe bound.
                rounding = 64.0 * np.finfo(float).eps
                r0 = np.abs(left_curvature) + np.abs(first_u)
                r1 = (
                    0.5 * (np.abs(cross_left) + np.abs(cross_right))
                    + np.abs(first_u)
                    + np.abs(middle_correction * u)
                )
                r2 = np.abs(right_curvature) + np.abs(last_u)
                # Near a stationary point, derivative evaluation can cancel
                # large spline terms. Bound those terms before cancellation,
                # including the rounding of the integrated terminal speed.
                segment, local = self._path_model._segments(self._grid[index])
                coefficients = self._path_model._normalized_coefficients
                coordinate_scale = self._path_model._coefficient_scale
                if coefficients is None:
                    coefficients = (
                        self._path_model.b,
                        self._path_model.c,
                        self._path_model.d,
                    )
                    coordinate_scale = 1.0
                cb, cc, cd = (
                    np.abs(
                        _scale_units(
                            block[segment],
                            coordinate_scale,
                            self._speed_scale,
                            2,
                            divisors=(limits,),
                        )
                    )
                    for block in coefficients
                )
                far = np.abs(local) + ds
                first_magnitude = cb + far * (2.0 * cc + 3.0 * far * cd)
                second_magnitude = 2.0 * cc + 6.0 * far * cd
                state_magnitude = np.abs(initial) + np.abs(2.0 * ds * u)
                geometry_magnitude = (
                    second_magnitude * state_magnitude + first_magnitude * np.abs(u)
                )
                r0 += geometry_magnitude
                r1 += geometry_magnitude
                r2 += geometry_magnitude
                result[begin : begin + index.size] = np.maximum.reduce(
                    (
                        np.max(np.abs(g0) + rounding * r0, axis=1),
                        np.max(np.abs(g1) + rounding * r1, axis=1),
                        np.max(np.abs(g2) + rounding * r2, axis=1),
                    )
                )
        return result

    def _repair_roundoff_profile(
        self,
        inverse_cap: np.ndarray,
        x: np.ndarray,
        conditioned: np.ndarray,
        derivatives: tuple[np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """Keep endpoint speeds and certify a conservative timing if needed."""
        tolerance = 1e-8
        bounds = self._acceleration_bounds(x, conditioned, derivatives)
        bad = conditioned[~np.isfinite(bounds) | (bounds > 1.0 + tolerance)]
        if bad.size == 0:
            return x
        intervals = np.arange(x.size - 1)

        def peak_acceleration(trial):
            values = self._acceleration_bounds(trial, intervals, derivatives)
            return float(values.max())

        def valid_speeds(trial):
            if (
                not np.isfinite(trial).all()
                or np.any(trial < 0.0)
                or np.any((trial[:-1] == 0.0) & (trial[1:] == 0.0))
            ):
                return False
            if trial[0] != x[0] or trial[-1] != x[-1]:
                return False
            # Acceleration is certified in physical units. Its cancellation-
            # sensitive half-plane residual must not reject a physical repair.
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                velocity = inverse_cap * np.maximum(trial[:-1], trial[1:])
            return np.isfinite(velocity).all() and np.all(velocity <= 1.0 + 1e-10)

        def certify(trial, *, need_peak=True):
            valid = valid_speeds(trial)
            if not valid and not need_peak:
                return False, np.inf
            peak = peak_acceleration(trial)
            return valid and isfinite(peak) and peak <= 1.0 + tolerance, peak

        def flatten(indices):
            trial = x.copy()
            if indices.size == 0:
                return trial
            groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
            for group in groups:
                begin, end = int(group[0]), int(group[-1]) + 1
                if begin == 0 and end == x.size - 1 and x[0] != x[-1]:
                    continue
                value = (
                    x[0]
                    if begin == 0
                    else x[-1]
                    if end == x.size - 1
                    else np.min(x[begin : end + 1])
                )
                trial[begin : end + 1] = value
            return trial

        # Preserve the inexpensive local repair when it already certifies
        # the whole path. Additional uncertain intervals can require their
        # own plateau before a small global correction is useful.
        trial = flatten(bad)
        accepted, trial_peak = certify(trial)
        if accepted:
            return trial
        full_bounds = (
            bounds
            if conditioned.size == intervals.size
            else self._acceleration_bounds(x, intervals, derivatives)
        )
        all_bad = np.flatnonzero(
            ~np.isfinite(full_bounds) | (full_bounds > 1.0 + tolerance)
        )
        expanded = flatten(all_bad)

        # Bridge an uncertain neighborhood between unchanged outer nodes.
        # Gridpoints and spline knots remain in place; only squared speeds
        # are interpolated, and every resulting interval is still certified.
        bridged = x.copy()
        neighborhood = np.unique(
            np.clip(np.concatenate((all_bad - 1, all_bad, all_bad + 1)), 0, x.size - 2)
        )
        groups = (
            np.split(neighborhood, np.flatnonzero(np.diff(neighborhood) > 1) + 1)
            if neighborhood.size
            else []
        )
        for group in groups:
            begin, end = int(group[0]), int(group[-1]) + 1
            fraction = (self._grid[begin : end + 1] - self._grid[begin]) / (
                self._grid[end] - self._grid[begin]
            )
            bridged[begin : end + 1] = x[begin] + fraction * (x[end] - x[begin])
            bridged[begin], bridged[end] = x[begin], x[end]

        # Every proposal retains the requested endpoints. Keep the original
        # blend as a candidate and choose the shortest verified timing, so
        # a conservative plateau cannot worsen an existing feasible repair.
        base = x[0] + self._grid * (x[-1] - x[0])
        base[0], base[-1] = x[0], x[-1]
        base_bound = peak_acceleration(base)

        def blend(profile, full_bound):
            if not np.isfinite(base_bound) or base_bound >= 1.0:
                return None
            if np.isfinite(full_bound):
                weight = (
                    1.0
                    if full_bound <= 1.0
                    else min(1.0, (1.0 - base_bound) / (full_bound - base_bound))
                )
            else:
                weight = 0.5
            for iteration in range(12):
                candidate = base + weight * (profile - base)
                candidate[0], candidate[-1] = x[0], x[-1]
                # Only the initial retries use the peak to update the weight.
                accepted, bound = certify(candidate, need_peak=iteration < 3)
                if accepted:
                    return candidate
                if iteration < 3 and isfinite(bound):
                    weight *= max(
                        0.0,
                        1.0 - 2.0 * max(bound - 1.0, 64.0 * np.finfo(float).eps),
                    )
                else:
                    weight *= 0.5
            return None

        best, best_time = None, np.inf
        # Reuse the whole-path certificates already computed for x and
        # the local plateau. Each new proposal needs only one bound.
        proposals = (
            (x, float(full_bounds.max())),
            (trial, trial_peak),
            (expanded, None),
            (bridged, None),
        )
        for index, (profile, bound) in enumerate(proposals):
            if any(np.array_equal(profile, prev) for prev, _ in proposals[:index]):
                continue
            # x and the original plateau have already failed certification.
            accepted = False
            if bound is None:
                accepted, bound = certify(profile)
            candidate = profile if accepted else blend(profile, bound)
            if candidate is None:
                continue
            speeds = np.sqrt(candidate)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                dt = (
                    2.0 * np.diff(self._grid) / (speeds[:-1] + speeds[1:])
                ) / self._speed_scale
                times = np.cumsum(dt)
            if (
                not np.isfinite(times).all()
                or np.any(dt <= 0.0)
                or np.any(np.diff(times) <= 0.0)
            ):
                continue
            time = float(times[-1])
            if time < best_time:
                best, best_time = candidate, time
        if best is not None:
            return best
        raise ValueError(
            "path timing is not numerically resolvable; adjust gridpoints or waypoint spacing"
        )

    @staticmethod
    def _solve_intervals(
        a: np.ndarray,
        b: np.ndarray,
        inverse_cap: np.ndarray,
        projected: np.ndarray,
        start_x: float,
        end_x: float,
    ) -> np.ndarray:
        lower, upper = _controllable_bounds(a, b, inverse_cap, projected, end_x)
        start_min = 0.0 if lower is None else lower[0]
        tolerance = 1e-12 * max(start_x, start_min, upper[0])
        if start_x < start_min - tolerance or start_x > upper[0] + tolerance:
            raise ValueError("start velocity cannot reach the requested end velocity")

        # Apply the same rounding to the independent upper bound on y
        # as to every strip with a zero x coefficient. Keep the unrounded
        # controllable limit for detecting exact stops.
        reachable_caps = np.divide(
            1.0 + _TRANSITION_ROUNDOFF,
            inverse_cap,
            out=np.full_like(inverse_cap, np.inf),
            where=inverse_cap > 0.0,
        )
        np.minimum(upper[1:], reachable_caps, out=reachable_caps)
        positive = b > 0.0
        all_positive = positive.all(axis=1)
        if all_positive.all():
            positive = None
            max_stop_a = a.max(axis=1, initial=0.0)
        else:
            max_stop_a = a.max(axis=1, where=positive, initial=0.0)

        # At a node the incoming velocity limit may be tighter than its
        # backward cap. Use the tighter limit after the initial ramp.
        x = np.empty_like(upper)
        x[0] = start_x
        guess, reachable = _batch_limits(
            a, b, positive, reachable_caps, x, forward=True, lower=lower
        )
        stop_threshold = 1.0 - _TRANSITION_ROUNDOFF
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            pending = max_stop_a * x[:-1] >= stop_threshold
        if lower is not None:
            pending &= lower[1:] == 0.0
        # A changed input or a possible stop needs a fresh transition.
        # Follow the dependency chain until the predicted speed is exact.
        pending[1:] |= x[1:-1] != guess[:-1]
        index = -1
        for start in np.flatnonzero(pending):
            if start <= index:
                continue
            index = int(start)
            while index < len(a):
                lo = 0.0 if lower is None else lower[index + 1]
                stop = lo == 0.0 and max_stop_a[index] * x[index] >= stop_threshold
                mask = None if all_positive[index] else positive[index]
                value = _forward_limits(
                    a[index],
                    b[index],
                    x[index],
                    upper[index + 1] if stop else None,
                    mask,
                )
                reachable[index] = min(reachable_caps[index], value)
                x[index + 1] = max(lo, reachable[index])
                if x[index + 1] == guess[index]:
                    break
                index += 1
        if lower is not None:
            _check_forward_bounds(a, b, inverse_cap, x[:-1], lower[1:], reachable)
        return x

    def sample(
        self, times: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        query = real_array(times, name="sample times").reshape(-1)
        finite = isfinite(query[0]) if query.size == 1 else np.isfinite(query).all()
        if not finite:
            raise ValueError("sample times must be finite")
        # Budget one row of joint data plus position, speed and acceleration
        # along the path. Write large batches directly into the final arrays.
        chunk = max(1, (1 << 16) // (self.dof + 3))
        if not self._sparse_spline and query.size <= chunk:
            return self._sample_block(query)
        shape = (query.size, self.dof)
        q, velocity, acceleration = np.empty(shape), np.empty(shape), np.empty(shape)
        for begin in range(0, query.size, chunk):
            rows = slice(begin, begin + chunk)
            self._sample_block(
                query[rows], (q[rows], velocity[rows], acceleration[rows])
            )
        return q, velocity, acceleration

    def _sample_nodes(self, elapsed, single: bool):
        """Select timing nodes, exact endpoints and rows near the end."""
        times = self._result.times
        last = times.size - 1
        # When every query uses the last node, evaluate its derivatives
        # just once. Check the first query before scanning the whole block.
        if (
            not single
            and elapsed.size > 1
            and self._tail_time <= elapsed[0] < times[-1]
            and self._slow_steps is None
            and np.geterr()["under"] == "ignore"
        ):
            earliest = elapsed.min()
            if earliest >= self._tail_time and times[-1] - earliest < 0.5 * (
                times[-1] - times[-2]
            ):
                return last, (elapsed == times[-1]).nonzero()[0], slice(None)

        # Use the prescribed speed at the terminal node. Reintegrating
        # from its predecessor can lose small end speeds to cancellation.
        node = times[1:].searchsorted(elapsed, side="right")
        if single:
            terminal = node == last
            if terminal or elapsed < self._tail_time:
                return node, terminal, None
            rows = slice(None)
            near = elapsed
        else:
            candidates = (elapsed >= self._tail_time).nonzero()[0]
            # Uniform sampling usually includes just the terminal sample.
            if not candidates.size or (
                candidates.size == 1 and elapsed[candidates[0]] >= times[-1]
            ):
                return node, candidates, None
            interior = elapsed[candidates] < times[-1]
            rows, terminal = candidates[interior], candidates[~interior]
            if not rows.size:
                return node, terminal, None
            # One interior query near the end needs only scalar timing
            # arithmetic. Keep array operations for underflow diagnostics.
            if rows.size == 1 and np.geterr()["under"] == "ignore":
                rows = int(rows[0])
            near = elapsed[rows]

        # Use the closer endpoint on the last timing interval. Earlier
        # rows on clustered grids keep their own speed and acceleration.
        reverse = times[-1] - near < 0.5 * (times[-1] - times[-2])
        if single:
            if reverse:
                node = last
        elif isinstance(rows, int):
            if reverse:
                node[rows] = last
        else:
            node[rows[reverse]] = last
            # The indices from nonzero are sorted and unique. Use views
            # for consecutive rows to avoid copying the joint derivatives.
            begin = int(rows[0])
            if rows[-1] == begin + rows.size - 1:
                rows = slice(begin, begin + rows.size)
        return node, terminal, rows

    def _sample_path(self, query: np.ndarray, *, single: bool):
        """Evaluate the time law at one instant or a column of instants."""
        result = self.result
        if single:
            # NumPy's clipping of negative zero depends on the version.
            # Match the batch operation at the lower endpoint.
            elapsed = query[0]
            if elapsed <= 0.0:
                elapsed = query.clip(0.0, result.duration)[0]
            elif elapsed > result.duration:
                elapsed = result.duration
        else:
            elapsed = query.clip(0.0, result.duration)
        node, terminal, rows = self._sample_nodes(elapsed, single)
        elapsed -= result.times[node]
        start = self._grid[node]
        if self._speed_scale != 1.0 or self._slow_steps is not None:
            elapsed *= self._speed_scale
            speed = self._normalized_speeds[node]
            accelerations = self._normalized_u
        else:
            speed = result.path_speeds[node]
            accelerations = result.path_accelerations
        # The terminal node takes the acceleration of the previous step.
        one_node = not isinstance(node, np.ndarray)
        if one_node:
            if node == accelerations.size:
                node -= 1
        elif rows is not None:
            np.minimum(node, accelerations.size - 1, out=node)
        elif terminal.size:
            node[terminal] = accelerations.size - 1
        accel = accelerations[node]
        slow = None
        if self._slow_steps is not None:
            slow = self._slow_steps[node]
            speed[slow] *= _SLOW_SPEED_FACTOR
            elapsed[slow] /= _SLOW_SPEED_FACTOR
        tail = None
        if rows is not None:
            if one_node:
                dt, anchor, rate, u, interval = elapsed, start, speed, accel, node
            else:
                dt, anchor = elapsed[rows], start[rows]
                rate, u, interval = speed[rows], accel[rows], node[rows]
            with np.errstate(under="ignore"):
                change = u * dt
                offset = (anchor - 1.0) + dt * (rate + 0.5 * change)
            left = self._grid[interval] - 1.0
            right = self._grid[interval + 1] - 1.0
            # Evaluate the spline at s = 1 and shift its polynomial
            # directly by the offset without rounding 1 + offset.
            if single or isinstance(rows, int):
                offset = min(max(offset, left), right)
                if single:
                    speed = max(speed + change, 0.0)
                    return None, speed, accel, terminal, slow, (rows, offset)
                # Keep the row dimension when updating joint derivatives.
                tail = slice(rows, rows + 1), offset
            else:
                offset.clip(left, right, out=offset)
                tail = rows, offset[:, None]
            if one_node:
                # No absolute path coordinates are needed. Shift each
                # sample from the same endpoint by its own offset.
                speed = np.maximum(0.0, speed + change)[:, None]
                # A spline has one tangent per sample, but a line needs
                # the time dimension from its acceleration column.
                if self.waypoints.shape[0] == 2:
                    accel = np.full(speed.shape, accel)
                return None, speed, accel, terminal, slow, tail
            speed[rows] += change
            elapsed[rows] = 0.0
        if self._grid[1] <= _GRID_ROUNDOFF:
            # A genuine knot can be closer to zero than the grid snapping
            # tolerance. Its scaled elapsed time can square to zero even
            # when the displacement from rest is representable.
            change = accel * elapsed
            s = start + speed * elapsed + 0.5 * change * elapsed
            speed += change
        else:
            s = start + speed * elapsed + 0.5 * accel * np.square(elapsed)
            speed += accel * elapsed
        if single:
            s = min(max(s, start), self._grid[node + 1])
            speed = max(speed, 0.0)
        else:
            s.clip(start, self._grid[node + 1], out=s)
            np.maximum(0.0, speed, out=speed)
            if tail is not None:
                s[rows] = 1.0
            s, speed, accel = s[:, None], speed[:, None], accel[:, None]
        return s, speed, accel, terminal, slow, tail

    def _sample_block(
        self, query: np.ndarray, out=(None, None, None)
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q, velocity, acceleration = (None, None, None) if self._sparse_spline else out
        # Keep array operations when writing into the last row of an
        # output buffer or preserving NumPy underflow diagnostics.
        single = (
            query.size == 1
            and q is None
            and self._slow_steps is None
            and np.geterr()["under"] == "ignore"
        )
        s, speed, accel, terminal, slow, tail = self._sample_path(query, single=single)
        coordinate_scale = self._path_model._coefficient_scale
        if self.waypoints.shape[0] == 2:
            # An affine path has a single slope vector and no curvature.
            # Broadcast that vector directly into the three output arrays.
            slope = self._path_model.b
            if coordinate_scale is not None:
                slope = self._path_model._normalized_coefficients[0]
            # Preserve the signed zeros from adding the zero curvature
            # terms of the general spline.
            slope = slope + 0.0
            if s is not None:
                q = np.multiply(s, slope, out=q)
                if coordinate_scale is not None:
                    with np.errstate(under="ignore"):
                        q *= coordinate_scale
                q += self.waypoints[0]
            if tail is not None:
                rows, offset = tail
                with np.errstate(under="ignore"):
                    delta = offset * slope
                    if coordinate_scale is not None:
                        delta *= coordinate_scale
                if s is None:
                    q = np.add(self.waypoints[-1], delta, out=delta if q is None else q)
                else:
                    q[rows] = self.waypoints[-1] + delta
                del delta
            velocity = np.multiply(slope, speed, out=velocity)
            acceleration = np.multiply(slope, accel, out=acceleration)
            acceleration += 0.0
        else:
            first = None
            if s is not None:
                # The velocity output is scratch during evaluation. The
                # returned first derivative can be reused for acceleration.
                q, first, acceleration = self._path_model._evaluate(
                    s, position=q, second=acceleration, scratch=velocity
                )
            if tail is not None:
                q, first, acceleration = self._shift_from_end(
                    tail, q, first, acceleration
                )
            # A short spline interval can overflow the acceleration strips
            # even with unscaled spline coefficients. In that case q_s * u
            # can overflow in solver units, while u alone can round to zero
            # in physical units. Combine the factors of each term by exponent.
            if coordinate_scale is None and self._normalized_acceleration_constraints:
                if velocity is None:
                    velocity = np.empty_like(first)
                velocity[:] = _scale_units(first, speed, self._speed_scale, 1)
                # Only restore path speed after computing joint velocity.
                # The former may underflow even when the latter is normal.
                with np.errstate(under="ignore"):
                    speed *= self._speed_scale
                acceleration[:] = _scale_units(acceleration, 1.0, speed, 2)
                first = _scale_units(first, accel, self._speed_scale, 2)
            else:
                velocity = np.multiply(first, speed, out=velocity)
                if coordinate_scale is None:
                    acceleration *= np.square(speed)
                else:
                    acceleration *= speed
                    acceleration *= speed
                first *= accel
            acceleration += first
            del first
        if slow is not None:
            # A tiny path acceleration can yield a representable joint
            # acceleration. Apply the local unit last, allowing subnormal
            # physical outputs like the stored path accelerations.
            with np.errstate(under="ignore"):
                self._apply_sample_units(velocity, acceleration)
                velocity[slow] /= _SLOW_SPEED_FACTOR
                acceleration[slow] /= _SLOW_SPEED_FACTOR**2
        elif coordinate_scale is not None or self._speed_scale != 1.0:
            self._apply_sample_units(velocity, acceleration)
        if self._boundary_velocity is not None:
            if self._result.path_speeds[0]:
                velocity[query <= 0.0] = self._boundary_velocity[0]
            if self._result.path_speeds[-1]:
                velocity[query >= self.duration] = self._boundary_velocity[-1]
        if self._sparse_spline:
            positions, velocities, accelerations = out
            # Preserve the zeros produced by the spline and velocity
            # arithmetic before filling in the moving joints.
            positions[:] = self.waypoints[0] + 0.0
            velocities[:] = speed * 0.0
            accelerations.fill(0.0)
            # The output slices contain whole rows. Write each row's
            # moving joints together, avoiding large column strides.
            cells = np.arange(0, positions.size, self.dof)[:, None] + self._moving_axes
            positions.reshape(-1)[cells] = q
            velocities.reshape(-1)[cells] = velocity
            accelerations.reshape(-1)[cells] = acceleration
            q, velocity, acceleration = out
        # Adding a rounded spline difference to a large offset can erase
        # the final coordinate even at the exact endpoint.
        if single:
            if terminal:
                q[0] = self.waypoints[-1]
        elif terminal.size:
            q[terminal] = self.waypoints[-1]
        return q, velocity, acceleration

    def _shift_from_end(self, tail, q, first, second):
        """Shift the final cubic from s = 1 by a small negative offset."""
        rows, offset = tail
        model = self._path_model
        b, c, d = model._normalized_coefficients or (model.b, model.c, model.d)
        end = self.waypoints[-1]
        if self._sparse_spline:
            end = end[self._moving_axes]
        if first is None:
            # All samples use the final cubic. Evaluate its derivatives
            # once and broadcast them directly in the Taylor expansion.
            slope, curvature = model._row_derivatives(
                1.0 - model.grid[-2], b[-1:], c[-1:], d[-1:]
            )
        else:
            slope, curvature = first[rows], second[rows]
        with np.errstate(under="ignore"):
            cubic = offset * d[-1:]
            delta = offset * (slope + offset * (0.5 * curvature + cubic))
            if model._coefficient_scale is not None:
                delta *= model._coefficient_scale
            tangent = slope + offset * (curvature + 3.0 * cubic)
            if first is None:
                second = np.add(curvature, 6.0 * cubic, out=second)
                q = np.add(end, delta, out=delta if q is None else q)
                return q, tangent, second
            first[rows] = tangent
            second[rows] = curvature + 6.0 * cubic
        q[rows] = end + delta
        return q, first, second

    def _apply_sample_units(self, velocity, acceleration):
        """Restore physical derivatives in place after applying the time law."""
        coordinate_scale = self._path_model._coefficient_scale
        if coordinate_scale is None:
            if self._normalized_acceleration_constraints:
                return  # Both units were applied before the derivative products.
            velocity_factor = acceleration_factor = self._speed_scale
            acceleration *= self._speed_scale
        else:
            velocity_factor, acceleration_factor = self._sample_unit_factors
        for order, value, factor, limit in (
            (1, velocity, velocity_factor, self.max_velocity),
            (2, acceleration, acceleration_factor, self.max_acceleration),
        ):
            if not self._near_range_limit and factor is not None:
                value *= factor
                continue
            if self._sparse_spline:
                limit = limit[self._moving_axes]
            if factor is None:
                value[:] = _physical_derivative(
                    value, coordinate_scale, limit, order, speed=self._speed_scale
                )
            else:
                value[:] = _physical_derivative(value, factor, limit, order)

    def sample_uniform(
        self, count: int = 200
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not isinstance(count, Integral) or isinstance(count, bool):
            raise TypeError("count must be an integer")
        if count < 2:
            raise ValueError("count must be at least two")
        times = np.linspace(0.0, self.duration, count)
        return (times, *self.sample(times))


def retime_path(
    waypoints: Sequence[Sequence[float]],
    max_velocity: Sequence[float],
    max_acceleration: Sequence[float],
    **kwargs,
) -> ToppraTrajectory:
    """Convenience factory for :class:`ToppraTrajectory`."""

    return ToppraTrajectory(waypoints, max_velocity, max_acceleration, **kwargs)
