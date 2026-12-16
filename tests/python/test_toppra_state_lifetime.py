"""Trajectory construction owns inputs and releases temporary motion buffers."""

import gc
import weakref

import numpy as np
import pytest
from holistic_motion.trajectory import ToppraResult, ToppraTrajectory
from holistic_motion.trajectory.toppra import _NaturalCubicPath


@pytest.mark.parametrize("limit_name", ["max_velocity", "max_acceleration"])
def test_numpy_waypoints_are_owned_before_converting_limits(limit_name):
    points = np.array([[0.0], [1.0]])
    expected = points.copy()

    class MutatingLimit:
        def __array__(self, dtype=None, copy=None):
            points[-1, 0] = 2.0
            return np.array([1.0], dtype=dtype)

    limits = {"max_velocity": [1.0], "max_acceleration": [2.0]}
    limits[limit_name] = MutatingLimit()
    trajectory = ToppraTrajectory(points, **limits, grid_size=17)
    assert points[-1, 0] == 2.0
    np.testing.assert_array_equal(trajectory.waypoints, expected)
    sampled, *_ = trajectory.sample([0.0, trajectory.duration])
    np.testing.assert_allclose(sampled, expected, atol=1e-15)


@pytest.mark.parametrize("boundary", ["start_path_velocity", "end_path_velocity"])
def test_numpy_boundary_speed_is_owned_before_converting_grid(boundary):
    speed = np.array(0.2)
    options = {"start_path_velocity": 0.2, "end_path_velocity": 0.2}
    grid = np.linspace(0.0, 1.0, 17)
    reference = ToppraTrajectory(
        [[0.0], [1.0]], [1.0], [2.0], gridpoints=grid, **options
    )

    class MutatingGrid:
        def __array__(self, dtype=None, copy=None):
            speed[...] = 0.8
            return np.array(grid, dtype=dtype)

    options[boundary] = speed
    trajectory = ToppraTrajectory(
        [[0.0], [1.0]], [1.0], [2.0], gridpoints=MutatingGrid(), **options
    )
    assert speed == 0.8
    np.testing.assert_array_equal(
        trajectory.result.path_speeds, reference.result.path_speeds
    )
    np.testing.assert_array_equal(trajectory.result.times, reference.result.times)


def test_numpy_result_duration_is_an_owned_scalar():
    duration = np.array(1.0)
    result = ToppraResult([0.0, 1.0], [1.0, 1.0], [0.0], [0.0, 1.0], duration)
    duration[...] = np.nan
    assert isinstance(result.duration, float)
    assert result.duration == 1.0
    assert result.duration == result.times[-1]


def _assert_arrays_released(references):
    # PyPy can finalize a native NumPy view and its backing array in
    # different collections. Allow for chains of slices and broadcasts.
    assert references
    for _ in range(6):
        gc.collect()
        if all(reference() is None for reference in references):
            return
    pytest.fail("construction arrays are still reachable")


@pytest.mark.parametrize("grid_size", [64, 2048])
@pytest.mark.parametrize("linear", [False, True])
def test_numpy_grid_positions_are_released_before_constraint_construction(
    monkeypatch, grid_size, linear
):
    positions = []
    evaluate = _NaturalCubicPath.evaluate_all
    coefficients = ToppraTrajectory._interval_coefficients

    def observe_positions(path, grid):
        values = evaluate(path, grid)
        positions.append((weakref.ref(values[0]), values[0].nbytes))
        return values

    def coefficients_after_release(trajectory, *args):
        _assert_arrays_released([reference for reference, _ in positions])
        return coefficients(trajectory, *args)

    monkeypatch.setattr(_NaturalCubicPath, "evaluate_all", observe_positions)
    monkeypatch.setattr(
        ToppraTrajectory, "_interval_coefficients", coefficients_after_release
    )
    points = [[0.0, 0.0, 0.0], [1.0, 0.5, -0.25]]
    if not linear:
        points.insert(1, [0.5, 0.2, -0.25])
    trajectory = ToppraTrajectory(
        points,
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
        grid_size=grid_size,
    )
    evaluations = 2 if linear else trajectory.result.gridpoints.size
    assert sum(size for _, size in positions) == evaluations * 3 * 8
    sampled, *_ = trajectory.sample([0.0, trajectory.duration])
    np.testing.assert_allclose(sampled, trajectory.waypoints[[0, -1]], atol=1e-15)


@pytest.mark.parametrize("clock", [1.0, 1e-90])
def test_numpy_regular_grid_releases_derivatives_before_reachability(
    monkeypatch, clock
):
    derivatives = []
    coefficients = ToppraTrajectory._interval_coefficients
    solve = ToppraTrajectory._solve_intervals

    def observe(trajectory, first, second):
        derivatives.extend((weakref.ref(first), weakref.ref(second)))
        return coefficients(trajectory, first, second)

    def solve_after_release(*args):
        _assert_arrays_released(derivatives)
        derivatives.clear()
        return solve(*args)

    monkeypatch.setattr(ToppraTrajectory, "_interval_coefficients", observe)
    monkeypatch.setattr(
        ToppraTrajectory, "_solve_intervals", staticmethod(solve_after_release)
    )
    trajectory = ToppraTrajectory(
        [[0.0, 0.0], [0.3, 0.5], [1.0, 1.0]],
        np.full(2, clock),
        np.array([2.0, 1e12]) * clock**2,
        grid_size=513,
        end_path_velocity=0.1 * clock,
    )
    assert not derivatives
    assert trajectory.result.path_speeds[-1] == 0.1 * clock


@pytest.mark.parametrize("count", [2, 7])
@pytest.mark.parametrize("clock", [1.0, 1e-90])
def test_numpy_sampling_releases_grid_derivatives(monkeypatch, count, clock):
    derivatives = []
    grids = []
    evaluate = _NaturalCubicPath.evaluate_all

    def observe_derivatives(path, grid):
        values = evaluate(path, grid)
        grids.append(weakref.ref(grid))
        derivatives.extend(weakref.ref(value) for value in values[1:])
        return values

    monkeypatch.setattr(_NaturalCubicPath, "evaluate_all", observe_derivatives)
    points = np.random.default_rng(259).normal(size=(count, 7))
    trajectory = ToppraTrajectory(
        points,
        np.full(7, clock),
        np.full(7, 2.0 * clock**2),
        end_path_velocity=0.001 * clock,
        grid_size=257,
    )
    result = trajectory.result
    temporary_grids = [grid for grid in grids if grid() is not result.gridpoints]
    assert derivatives
    _assert_arrays_released(derivatives + temporary_grids)
    position, velocity, acceleration = trajectory.sample(result.times)
    np.testing.assert_allclose(position[[0, -1]], points[[0, -1]], atol=1e-12)
    assert np.max(np.abs(velocity) / clock) <= 1.0 + 1e-9
    assert np.max(np.abs(acceleration) / clock**2) <= 2.0 + 1e-8


@pytest.mark.parametrize("limit_name", ["max_velocity", "max_acceleration"])
def test_torch_validates_owned_waypoints_after_converting_limits(limit_name):
    torch = pytest.importorskip("torch")
    from holistic_motion.trajectory import TorchToppraTrajectory

    points = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    expected = points.clone()

    class MutatingLimit(list):
        @property
        def dtype(self):
            points.fill_(float("nan"))
            return torch.float64

    limits = {"max_velocity": [1.0], "max_acceleration": [2.0]}
    limits[limit_name] = MutatingLimit([1.0])
    trajectory = TorchToppraTrajectory(points, **limits, grid_size=17)
    assert torch.isnan(points).all()
    duration = trajectory.duration
    sampled, *_ = trajectory.sample(torch.stack((torch.zeros_like(duration), duration)))
    torch.testing.assert_close(sampled, expected, rtol=0.0, atol=1e-15)


def test_torch_grid_derivatives_are_released_before_timing_solve(monkeypatch):
    torch = pytest.importorskip("torch")
    from holistic_motion.trajectory import TorchToppraTrajectory

    derivatives = []
    evaluate = TorchToppraTrajectory._evaluate
    solve = TorchToppraTrajectory._solve

    def observe_derivatives(trajectory, grid, **kwargs):
        values = evaluate(trajectory, grid, **kwargs)
        if not kwargs.get("position", True):
            derivatives.extend(weakref.ref(value) for value in values[1:])
        return values

    def solve_after_release(trajectory, *args):
        gc.collect()
        gc.collect()
        assert derivatives and all(reference() is None for reference in derivatives)
        return solve(trajectory, *args)

    monkeypatch.setattr(TorchToppraTrajectory, "_evaluate", observe_derivatives)
    monkeypatch.setattr(TorchToppraTrajectory, "_solve", solve_after_release)
    with torch.no_grad():
        trajectory = TorchToppraTrajectory(
            torch.tensor([[0.0], [1.0]], dtype=torch.float64),
            1.0,
            2.0,
            grid_size=129,
        )
        assert torch.isfinite(trajectory.duration)


def test_torch_physical_result_sources_are_released_without_changing_sampling(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    from holistic_motion.trajectory import TorchToppraTrajectory

    clone_sources = {}
    clone = torch.Tensor.clone

    def observe_clone(source, *args, **kwargs):
        result = clone(source, *args, **kwargs)
        clone_sources[id(result)] = (
            weakref.ref(source),
            source.numel() * source.element_size(),
        )
        return result

    monkeypatch.setattr(torch.Tensor, "clone", observe_clone)
    with torch.no_grad():
        points = torch.tensor([[[0.0], [1.0]], [[0.0], [2.0]]], dtype=torch.float64)
        trajectory = TorchToppraTrajectory(points, 1.0, 2.0, grid_size=129)
        result = trajectory.result
        physical_sources = [
            clone_sources[id(value)]
            for value in (result.path_speeds, result.path_accelerations)
        ]
        gc.collect()
        gc.collect()
        assert all(reference() is None for reference, _ in physical_sources)
        assert sum(size for _, size in physical_sources) == 2 * (129 + 128) * 8

        times = trajectory.duration[:, None] * torch.linspace(0.0, 1.0, 19)
        expected = trajectory.sample(times)
        result.path_speeds.fill_(100.0)
        result.path_accelerations.fill_(-100.0)
        for actual, reference in zip(trajectory.sample(times), expected):
            torch.testing.assert_close(actual, reference)
