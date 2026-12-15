"""Numerical checks for long and large-coordinate natural cubic splines."""

import warnings

import numpy as np
import pytest
from holistic_motion.trajectory.toppra import _NaturalCubicPath


@pytest.mark.parametrize("count", [3, 12, 100, 1000])
@pytest.mark.parametrize("dof", [1, 7])
@pytest.mark.parametrize("coordinate", [1e160, 1e200, 1e280])
@pytest.mark.parametrize("nonuniform", [False, True])
def test_large_coordinate_spline_matches_dimensionless_reference(
    count, dof, coordinate, nonuniform
):
    generator = np.random.default_rng(27317)
    if nonuniform:
        grid = np.r_[0.0, np.cumsum(generator.uniform(0.5, 1.5, count - 1))]
        grid /= grid[-1]
    else:
        grid = np.linspace(0.0, 1.0, count)
    values = generator.uniform(-0.25, 0.25, (count, dof))
    reference = _NaturalCubicPath(grid, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = _NaturalCubicPath(grid, values * coordinate)
        query = np.unique(np.r_[grid, 0.5 * (grid[:-1] + grid[1:])])
        motion = actual.evaluate_all(query)
    expected = reference.evaluate_all(query)
    for value, target in zip(motion, expected):
        tolerance = 64.0 * np.finfo(float).eps * max(1.0, np.max(np.abs(target)))
        assert np.isfinite(value).all()
        np.testing.assert_allclose(
            value / coordinate, target, rtol=5e-11, atol=tolerance
        )
    np.testing.assert_allclose(actual.evaluate(grid) / coordinate, values, atol=2e-13)
    for name in ("b", "c", "d"):
        target = getattr(reference, name)
        tolerance = 64.0 * np.finfo(float).eps * max(1.0, np.max(np.abs(target)))
        np.testing.assert_allclose(
            getattr(actual, name) / coordinate, target, rtol=5e-11, atol=tolerance
        )


@pytest.mark.parametrize("count", [642, 643])
def test_long_spline_matches_separate_axes_across_flat_sections(count):
    # An isolated change on a flat axis can still affect derivatives several
    # blocks away. Cover both a full and a partial final block, with the
    # remaining axes moving independently or staying at signed zero.
    grid = np.linspace(0.0, 1.0, count)
    values = np.zeros((count, 7))
    values[[1, count // 2, -2], :3] = np.eye(3)
    values[:, 3] = grid
    values[:, 4] = np.sin(3.0 * grid)
    values[:, 5] = np.random.default_rng(604).uniform(-1.0, 1.0, count)
    values[::2, 6] = -0.0
    combined = _NaturalCubicPath(grid, values)
    separate = [_NaturalCubicPath(grid, axis[:, None]) for axis in values.T]
    for name in ("b", "c", "d"):
        expected = np.column_stack([getattr(path, name) for path in separate])
        actual = getattr(combined, name)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def test_spline_accepts_unaligned_interval_widths():
    aligned = np.linspace(0.1, 0.2, 17)
    storage = bytearray(aligned.nbytes + 1)
    unaligned = np.frombuffer(storage, dtype=float, offset=1)
    unaligned[:] = aligned
    slopes = np.sin(aligned[:, None] * [1.0, 2.0, 3.0])
    coefficients = _NaturalCubicPath._derivative_coefficients
    for actual, expected in zip(
        coefficients(unaligned, slopes), coefficients(aligned, slopes)
    ):
        np.testing.assert_array_equal(actual, expected)
