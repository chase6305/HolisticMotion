import numpy as np
import pytest
from holistic_motion.trajectory import ToppraResult, ToppraTrajectory, retime_path
from holistic_motion.trajectory.toppra import _NaturalCubicPath


@pytest.mark.parametrize("count", [2, 3, 17, 100])
def test_natural_spline_interpolates_and_preserves_c2_continuity(count):
    generator = np.random.default_rng(482)
    grid = np.cumsum(generator.uniform(0.01, 0.5, count))
    grid = (grid - grid[0]) / (grid[-1] - grid[0])
    values = generator.normal(size=(count, 4))

    path = _NaturalCubicPath(grid, values)

    np.testing.assert_allclose(path.evaluate(grid), values, atol=1e-12)
    np.testing.assert_allclose(path.evaluate(grid[[0, -1]], order=2), 0.0, atol=1e-9)
    # Evaluate each polynomial at its right endpoint; the next polynomial
    # starts at delta=0. This checks both derivatives without finite differences.
    delta = np.diff(grid)[:-1, None]
    left_first = path.b[:-1] + delta * (2.0 * path.c[:-1] + 3.0 * delta * path.d[:-1])
    left_second = 2.0 * path.c[:-1] + 6.0 * delta * path.d[:-1]
    np.testing.assert_allclose(left_first, path.b[1:], rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(left_second, 2.0 * path.c[1:], rtol=1e-11, atol=1e-9)


@pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
def test_combined_spline_evaluation_matches_individual_polynomials(dtype):
    grid = np.array([0.0, 0.07, 0.31, 0.83, 1.0])
    values = np.random.default_rng(750).normal(size=(grid.size, 7)).astype(dtype)
    values[::2, 3], values[1::2, 3] = 0.0, -0.0
    path = _NaturalCubicPath(grid, values)
    times = np.r_[grid, np.linspace(0.0, 1.0, 127)][::-1]
    for query in (times, times[20]):
        for order, actual in enumerate(path.evaluate_all(query)):
            expected = path.evaluate(query, order=order)
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def test_natural_spline_two_waypoints_is_linear():
    path = _NaturalCubicPath(np.array([0.0, 1.0]), np.array([[1.0, 2.0], [3.0, -2.0]]))
    query = np.array([0.0, 0.25, 0.75, 1.0])
    np.testing.assert_allclose(
        path.evaluate(query), [1.0, 2.0] + query[:, None] * [2.0, -4.0]
    )
    np.testing.assert_allclose(
        path.evaluate(query, order=1), np.tile([2.0, -4.0], (4, 1))
    )
    np.testing.assert_allclose(path.evaluate(query, order=2), 0.0)


def test_toppra_retimes_multijoint_path_with_zero_boundaries():
    trajectory = retime_path(
        [[0.0, 0.0], [0.4, -0.2], [1.0, 0.5]],
        [1.0, 0.8],
        [2.0, 1.5],
        grid_size=120,
    )
    times, position, velocity, acceleration = trajectory.sample_uniform(300)
    assert trajectory.duration > 0.0
    np.testing.assert_allclose(position[0], [0.0, 0.0])
    np.testing.assert_allclose(position[-1], [1.0, 0.5])
    np.testing.assert_allclose(velocity[[0, -1]], 0.0, atol=1e-9)
    assert np.max(np.abs(velocity), axis=0)[0] <= 1.0 + 1e-6
    assert np.max(np.abs(velocity), axis=0)[1] <= 0.8 + 1e-6
    assert np.all(np.max(np.abs(acceleration), axis=0) <= [2.0 + 1e-6, 1.5 + 1e-6])
    assert np.all(np.diff(times) > 0.0)


def test_toppra_validates_inputs_and_boundary_velocity():
    with pytest.raises(ValueError, match="distinct"):
        ToppraTrajectory([[0.0], [0.0]], [1.0], [1.0])
    with pytest.raises(ValueError, match="strictly positive"):
        ToppraTrajectory([[0.0], [1.0]], [0.0], [1.0])
    with pytest.raises(ValueError, match="boundary"):
        ToppraTrajectory([[0.0], [1.0]], [1.0], [1.0], start_path_velocity=2.0)
    with pytest.raises(ValueError, match="finite"):
        ToppraTrajectory([[0.0], [1.0]], [1.0], [1.0], start_path_velocity=float("nan"))
    with pytest.raises(TypeError, match="grid_size"):
        ToppraTrajectory([[0.0], [1.0]], [1.0], [1.0], grid_size=20.5)


def test_toppra_clamps_sample_times():
    trajectory = ToppraTrajectory([[0.0], [1.0]], [1.0], [2.0])
    position, _, _ = trajectory.sample([-1.0, trajectory.duration + 1.0])
    np.testing.assert_allclose(position[:, 0], [0.0, 1.0])


def test_toppra_result_is_an_immutable_snapshot():
    trajectory = ToppraTrajectory([[0.0], [1.0]], [1.0], [2.0])
    expected, _, _ = trajectory.sample_uniform(10)[1:]

    with pytest.raises(ValueError, match="read-only"):
        trajectory.result.path_speeds[0] = 10.0
    with pytest.raises(ValueError, match="read-only"):
        trajectory.waypoints[0, 0] = 10.0
    with pytest.raises(ValueError, match="read-only"):
        trajectory.max_velocity[0] = 10.0
    with pytest.raises(AttributeError):
        trajectory.result = trajectory.result

    actual, _, _ = trajectory.sample_uniform(10)[1:]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"gridpoints": [0.0, 0.0]}, "gridpoints"),
        ({"path_speeds": [0.0, -1.0]}, "non-negative"),
        ({"times": [0.0, -1.0], "duration": -1.0}, "duration"),
        ({"duration": 2.0}, "final time"),
        ({"path_accelerations": [1.0]}, "path dynamics"),
    ],
)
def test_toppra_result_rejects_inconsistent_snapshots(kwargs, message):
    values = {
        "gridpoints": [0.0, 1.0],
        "path_speeds": [1.0, 1.0],
        "path_accelerations": [0.0],
        "times": [0.0, 1.0],
        "duration": 1.0,
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ToppraResult(**values)


def test_toppra_sampling_uses_constant_acceleration_interval_dynamics():
    trajectory = ToppraTrajectory([[0.0], [1.0]], [1.0], [2.0], grid_size=20)
    interval = 0
    start_time = trajectory.result.times[interval]
    end_time = trajectory.result.times[interval + 1]
    elapsed = 0.5 * (end_time - start_time)
    expected_s = (
        trajectory.result.gridpoints[interval]
        + trajectory.result.path_speeds[interval] * elapsed
        + 0.5 * trajectory.result.path_accelerations[interval] * elapsed**2
    )

    position, velocity, _ = trajectory.sample([start_time + elapsed])

    np.testing.assert_allclose(position[0, 0], expected_s, atol=1e-12)
    np.testing.assert_allclose(
        velocity[0, 0],
        trajectory.result.path_speeds[interval]
        + trajectory.result.path_accelerations[interval] * elapsed,
        atol=1e-12,
    )


@pytest.mark.parametrize("boundary", [(0.1, 0.1), (0.0, 0.2), (0.2, 0.0)])
def test_toppra_preserves_boundary_speeds_and_continuous_limits(boundary):
    trajectory = ToppraTrajectory(
        [[0.0, 0.0], [0.4, -0.2], [1.0, 0.5]],
        [1.0, 1.0],
        [2.0, 2.0],
        start_path_velocity=boundary[0],
        end_path_velocity=boundary[1],
        grid_size=20,
    )

    np.testing.assert_allclose(
        trajectory.result.path_speeds[[0, -1]], boundary, atol=1e-14
    )
    _, _, velocity, acceleration = trajectory.sample_uniform(10001)
    assert np.max(np.abs(velocity)) <= 1.0 + 1e-8
    assert np.max(np.abs(acceleration)) <= 2.0 + 1e-8


@pytest.mark.parametrize("boundary", [(0.0, 1.0), (1.0, 0.0)])
def test_toppra_rejects_unreachable_boundary_speed(boundary):
    # The requested speed change needs distance 1 / (2 * 0.1) = 5,
    # but this path has length 1. Both endpoints satisfy the velocity bound.
    with pytest.raises(ValueError, match="velocity|infeasible"):
        ToppraTrajectory(
            [[0.0], [1.0]],
            [2.0],
            [0.1],
            start_path_velocity=boundary[0],
            end_path_velocity=boundary[1],
            grid_size=20,
        )


def test_toppra_reaches_nonzero_end_speed_when_zero_cannot_reach_it_locally():
    trajectory = ToppraTrajectory(
        [[0.0], [1.0]],
        [1.0],
        [1.0],
        start_path_velocity=1.0,
        end_path_velocity=1.0,
        grid_size=20,
    )
    np.testing.assert_allclose(trajectory.result.path_speeds, 1.0, atol=1e-12)
    assert trajectory.duration == pytest.approx(1.0)


def test_toppra_limits_are_owned_snapshots():
    velocity = np.array([1.0])
    acceleration = np.array([2.0])
    trajectory = ToppraTrajectory([[0.0], [1.0]], velocity, acceleration)
    velocity[0] = 3.0
    acceleration[0] = 4.0
    np.testing.assert_array_equal(trajectory.max_velocity, [1.0])
    np.testing.assert_array_equal(trajectory.max_acceleration, [2.0])


def test_toppra_result_rejects_times_inconsistent_with_motion():
    with pytest.raises(ValueError, match="timing"):
        ToppraResult([0.0, 1.0], [1.0, 1.0], [0.0], [0.0, 2.0], 2.0)


@pytest.mark.parametrize(
    "field, boundary, error",
    [
        ("duration", 1.0 + 2e-12, "final time"),
        ("gridpoints", 1.0 + (1e-12 + 1e-8), "timing"),
        ("path_accelerations", 0.5 * (1e-10 + 1e-8), "path dynamics"),
    ],
)
def test_toppra_result_preserves_the_interval_tolerances(field, boundary, error):
    def snapshot(value):
        values = {
            "gridpoints": [0.0, 1.0],
            "path_speeds": [1.0, 1.0],
            "path_accelerations": [0.0],
            "times": [0.0, 1.0],
            "duration": 1.0,
        }
        if field == "duration":
            values[field] = value
        else:
            values[field][-1] = value
        return ToppraResult(**values)

    snapshot(np.nextafter(boundary, 0.0))
    with pytest.raises(ValueError, match=error):
        snapshot(np.nextafter(boundary, np.inf))


def test_toppra_result_checks_block_boundaries_in_validation_order():
    count = (1 << 14) + 2
    grid = np.linspace(0.0, 1.0, count)
    times = grid.copy()
    speeds = np.ones(count)
    acceleration = np.zeros(count - 1)
    ToppraResult(grid, speeds, acceleration, times, 1.0)
    times[1] *= 0.5
    with pytest.raises(ValueError, match="timing"):
        ToppraResult(grid, speeds, acceleration, times, 1.0)
    # A later dynamics error still takes precedence over an earlier clock
    # error. The final interval starts at the previous block's last node.
    acceleration[-1] = 1.0
    with pytest.raises(ValueError, match="violates interval path dynamics"):
        ToppraResult(grid, speeds, acceleration, times, 1.0)
    acceleration[0] = 1.0
    speeds[-1] = 1e200
    with pytest.raises(ValueError, match="path dynamics must be finite"):
        ToppraResult(grid, speeds, acceleration, times, 1.0)


def test_toppra_result_rejects_overflowing_interval_products_without_warnings():
    largest = np.finfo(float).max
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="timing"):
            ToppraResult([0.0, 1.0], [2.0, 2.0], [0.0], [0.0, largest], largest)
        with pytest.raises(ValueError, match="path dynamics"):
            ToppraResult([0.0, 1.0], [0.0, 1e154], [-7.5e307], [0.0, 2e-154], 2e-154)
        with pytest.raises(ValueError, match="finite"):
            ToppraResult([-largest, largest], [1.0, 1.0], [0.0], [0.0, 1.0], 1.0)


def test_numpy_velocity_caps_compare_all_joint_extrema_in_an_interval():
    # The first two quadratics peak in magnitude at u = 1/2. Their
    # absolute extrema are 3 and 1. The third joint is linear. In the
    # final interval the tightest bound comes from the vertex at u = 1/4.
    controls = np.array(
        [
            [[0.0, 0.0, -2.0], [-6.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            [[4.0, 0.0, -2.0], [4.0, 2.0, 0.0], [2.0, 0.0, 2.0]],
            [[0.0, 0.0, -2.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            [[-6.0, 0.0, -2.0], [-7.0, 2.0, 0.0], [-4.0, 0.0, 2.0]],
        ]
    )
    with np.errstate(all="raise"):
        inverse_cap = ToppraTrajectory._inverse_velocity_caps(controls)
    np.testing.assert_array_equal(inverse_cap, [9.0, 16.0, 4.0, 6.25**2])


@pytest.mark.parametrize("seed", [3, 12, 421])
def test_toppra_bounds_polynomial_extrema_on_nonuniform_intervals(seed):
    points = np.random.default_rng(seed).normal(size=(6, 3))
    trajectory = ToppraTrajectory(
        points,
        [0.7, 1.0, 1.5],
        [1.0, 2.0, 0.8],
        gridpoints=[0.0, 0.03, 0.2, 0.4, 0.7, 0.96, 1.0],
    )
    _assert_polynomial_limits(trajectory)


def _assert_polynomial_limits(trajectory):
    from numpy.polynomial import polynomial as poly

    result = trajectory.result
    path = trajectory._path_model

    def extrema(coefficients):
        roots = poly.polyroots(poly.polyder(coefficients))
        candidates = [0.0, 1.0]
        candidates.extend(
            root.real
            for root in roots
            if abs(root.imag) < 1e-8 and 0.0 < root.real < 1.0
        )
        return poly.polyval(candidates, coefficients)

    # Independently find the extrema in the monomial basis, rather than
    # inspecting the Bernstein bounds used by the implementation.
    for index, ds in enumerate(np.diff(result.gridpoints)):
        start = result.gridpoints[index]
        segment = np.clip(
            np.searchsorted(path.grid, start, side="right") - 1, 0, len(path.d) - 1
        )
        x = [
            result.path_speeds[index] ** 2,
            result.path_speeds[index + 1] ** 2 - result.path_speeds[index] ** 2,
        ]
        first = path.evaluate([start], order=1)[0]
        second = path.evaluate([start], order=2)[0]
        for joint in range(trajectory.dof):
            derivative = np.array(
                [first[joint], ds * second[joint], 3.0 * ds**2 * path.d[segment, joint]]
            )
            speed_squared = poly.polymul(poly.polymul(derivative, derivative), x)
            acceleration = poly.polyadd(
                poly.polymul(poly.polyder(derivative) / ds, x),
                derivative * result.path_accelerations[index],
            )
            assert (
                np.max(extrema(speed_squared))
                <= trajectory.max_velocity[joint] ** 2 + 1e-9
            )
            assert (
                np.max(np.abs(extrema(acceleration)))
                <= trajectory.max_acceleration[joint] + 1e-9
            )


@pytest.mark.parametrize(
    "spatial_scale,time_scale", [(1.0, 1.0), (0.25, 4.0), (4.0, 0.25)]
)
def test_toppra_handles_nearly_zero_half_plane_coefficients(spatial_scale, time_scale):
    # Minimized by Hypothesis: a coefficient around 2.4e-15 used to turn
    # cancellation in 1 - a*x into a false 0.029-wide feasibility gap.
    points = spatial_scale * np.array(
        [[0.125, 0.0, -0.125], [0.25, 0.125, 0.125], [0.375, 0.0, 0.0]]
    )
    trajectory = ToppraTrajectory(
        points,
        np.full(3, 0.25 * spatial_scale * time_scale),
        np.full(3, 0.5 * spatial_scale * time_scale**2),
        grid_size=20,
    )
    assert trajectory.duration > 0.0
    position, velocity, _ = trajectory.sample([0.0, trajectory.duration])
    np.testing.assert_allclose(position, points[[0, -1]], atol=1e-12)
    np.testing.assert_allclose(velocity, 0.0, atol=1e-9)
    _assert_polynomial_limits(trajectory)


def test_toppra_random_paths_do_not_stop_before_the_last_interval():
    generator = np.random.default_rng(421)
    for _ in range(20):
        points = generator.normal(
            size=(generator.integers(3, 10), generator.integers(1, 8))
        )
        trajectory = ToppraTrajectory(
            points,
            np.ones(points.shape[1]),
            np.full(points.shape[1], 2.0),
            grid_size=20,
        )
        assert np.all(np.diff(trajectory.result.times) > 0.0)
        np.testing.assert_allclose(
            trajectory.sample([trajectory.duration])[0][0], points[-1], atol=1e-12
        )


@pytest.mark.parametrize("start,end", [(0.0, 0.0), (0.4, 0.0), (0.0, 0.3)])
@pytest.mark.parametrize("time_scale", [1e-4, 1.0, 1e4])
def test_toppra_linear_path_matches_analytic_reachable_speeds(start, end, time_scale):
    grid = np.r_[0.0, np.sort(np.random.default_rng(91).uniform(size=35)), 1.0]
    trajectory = ToppraTrajectory(
        [[0.0, 0.0], [1.0, -2.0]],
        np.array([0.8, 1.6]) * time_scale,
        np.array([1.5, 3.0]) * time_scale**2,
        start_path_velocity=start * time_scale,
        end_path_velocity=end * time_scale,
        gridpoints=grid,
    )
    expected_squared = np.minimum(
        0.8**2, np.minimum(start**2 + 3.0 * grid, end**2 + 3.0 * (1.0 - grid))
    )
    np.testing.assert_allclose(
        trajectory.result.path_speeds / time_scale,
        np.sqrt(expected_squared),
        rtol=1e-11,
        atol=1e-12,
    )
    expected_duration = np.sum(
        2.0
        * np.diff(grid)
        / (np.sqrt(expected_squared[:-1]) + np.sqrt(expected_squared[1:]))
    )
    assert trajectory.duration * time_scale == pytest.approx(expected_duration)


@pytest.mark.parametrize("grid_size", [11, 21, 101])
@pytest.mark.parametrize("custom", [False, True])
def test_toppra_near_coincident_grid_and_knots_do_not_create_tiny_intervals(
    grid_size, custom
):
    points = [[0.0], [0.1], [0.3], [1.0]]
    options = (
        {"gridpoints": np.linspace(0.0, 1.0, grid_size)}
        if custom
        else {"grid_size": grid_size}
    )
    trajectory = ToppraTrajectory(points, [1.0], [2.0], **options)
    grid = trajectory.result.gridpoints
    assert np.min(np.diff(grid)) > 1e-4
    assert np.max(np.diff(grid)) <= 1.0 / (grid_size - 1) + 1e-14
    assert np.isin(trajectory._waypoint_s, grid).all()
    np.testing.assert_allclose(
        trajectory.result.path_speeds**2,
        np.minimum(1.0, np.minimum(4.0 * grid, 4.0 * (1.0 - grid))),
        rtol=1e-11,
        atol=1e-12,
    )


@pytest.mark.parametrize("grid_size,duration", [(11, 6.0), (21, 5.5)])
def test_toppra_aligned_grid_has_no_roundoff_subdivisions(grid_size, duration):
    trajectory = ToppraTrajectory(
        np.arange(6)[:, None], [1.0], [2.0], grid_size=grid_size
    )
    assert trajectory.duration == pytest.approx(duration, abs=1e-12)
    assert len(trajectory.result.gridpoints) == grid_size


@pytest.mark.parametrize("grid_size", [2, 37, 129, 503])
def test_default_grid_matches_individual_segment_subdivisions(grid_size):
    # Dyadic knots make the exact subdivision counts independent of any
    # near-integer tolerance at the segment boundaries.
    knots = np.r_[0.0, np.cumsum(np.tile([1.0, 2.0, 3.0, 10.0], 8))] / 128.0
    trajectory = ToppraTrajectory(
        knots[:, None], [1.0], [2.0], grid_size=np.int64(grid_size)
    )
    counts = np.ceil(np.diff(knots) * (grid_size - 1)).astype(int)
    expected = np.concatenate(
        [
            np.linspace(start, end, count, endpoint=False)
            for start, end, count in zip(knots[:-1], knots[1:], counts)
        ]
        + [knots[-1:]]
    )
    np.testing.assert_array_equal(trajectory.result.gridpoints, expected)


def test_grid_size_cannot_overflow_into_a_coarse_grid():
    # Far outside the addressable array range, including on 64-bit builds.
    with np.errstate(all="raise"), pytest.raises(ValueError, match="grid_size"):
        ToppraTrajectory([[0.0], [0.5], [1.0]], [1.0], [2.0], grid_size=1 << 80)


@pytest.mark.parametrize("grid_size", [-10, 0, 1])
def test_toppra_rejects_too_small_grid_even_with_many_waypoints(grid_size):
    with pytest.raises(ValueError, match="grid_size"):
        ToppraTrajectory([[0.0], [0.5], [1.0]], [1.0], [2.0], grid_size=grid_size)


def test_toppra_custom_grid_snapping_preserves_short_spline_segments():
    points = [[0.0], [0.5], [0.5 + 2e-12], [1.0]]
    trajectory = ToppraTrajectory(
        points, [1.0], [2.0], gridpoints=[0.0, 0.25, 0.5, 0.75, 1.0]
    )
    assert np.isin(trajectory._waypoint_s, trajectory.result.gridpoints).all()
    assert np.min(np.diff(trajectory.result.gridpoints)) == pytest.approx(2e-12)


@pytest.mark.parametrize("dof", [1, 7, 32, 128])
@pytest.mark.parametrize("zero_coefficients", [False, True])
@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_numpy_projection_matches_general_half_plane_elimination(
    dof, zero_coefficients, scale
):
    from holistic_motion.trajectory.toppra import _projection_caps
    from toppra_reference import projection_cap

    generator = np.random.default_rng(20261014 + dof)
    aa = scale * generator.normal(size=(10, 3 * dof))
    bb = scale * generator.normal(size=aa.shape)
    if zero_coefficients:
        aa[:, ::4] = 0.0
        bb[:, ::3] = 0.0
    velocity_cap = scale * generator.uniform(0.1, 2.0, size=(10, 1))
    a = np.concatenate((aa, -aa, velocity_cap, np.zeros_like(velocity_cap)), axis=1)
    b = np.concatenate((bb, -bb, np.zeros_like(velocity_cap), velocity_cap), axis=1)
    expected = np.array([projection_cap(left, right) for left, right in zip(a, b)])
    np.testing.assert_allclose(
        _projection_caps(aa, bb, velocity_cap[:, 0]), expected, rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_numpy_projection_rejects_nonfinite_half_planes(invalid):
    from holistic_motion.trajectory.toppra import _projection_caps

    a = np.ones((2, 8))
    b = a.copy()
    a[1, 0] = invalid
    with pytest.raises(ValueError, match="constraints must be finite"):
        _projection_caps(a, b, np.ones(2))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("imaginary", [0.0, 0.1])
@pytest.mark.parametrize(
    "argument",
    [
        "waypoints",
        "max_velocity",
        "max_acceleration",
        "gridpoints",
        "start_path_velocity",
        "end_path_velocity",
    ],
)
def test_toppra_rejects_complex_inputs_without_discarding_imaginary_parts(
    argument, dtype, imaginary
):
    values = {
        "waypoints": [[0.0], [1.0]],
        "max_velocity": [1.0],
        "max_acceleration": [2.0],
        "gridpoints": [0.0, 0.5, 1.0],
        "start_path_velocity": 0.0,
        "end_path_velocity": 0.0,
    }
    values[argument] = np.array(values[argument], dtype=dtype) + imaginary * 1j
    with pytest.raises(TypeError, match="real"):
        ToppraTrajectory(**values)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("imaginary", [0.0, 0.1])
def test_toppra_rejects_complex_sample_times(dtype, imaginary):
    trajectory = ToppraTrajectory([[0.0], [1.0]], [1.0], [2.0], grid_size=25)
    times = np.array([0.0, trajectory.duration], dtype=dtype) + imaginary * 1j
    with pytest.raises(TypeError, match="sample times must be real"):
        trajectory.sample(times)


@pytest.mark.parametrize(
    "field", ["gridpoints", "path_speeds", "path_accelerations", "times", "duration"]
)
def test_toppra_result_rejects_complex_snapshots(field):
    values = {
        "gridpoints": [0.0, 1.0],
        "path_speeds": [1.0, 1.0],
        "path_accelerations": [0.0],
        "times": [0.0, 1.0],
        "duration": 1.0,
    }
    values[field] = np.array(values[field], dtype=np.complex128)
    with pytest.raises(TypeError, match="real"):
        ToppraResult(**values)


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_toppra_rejects_object_arrays_of_complex_scalars(imaginary):
    points = np.array(
        [[np.complex128(imaginary * 1j)], [np.complex128(1.0 + imaginary * 1j)]],
        dtype=object,
    )
    with pytest.raises(TypeError, match="real"):
        ToppraTrajectory(points, [1.0], [2.0])


def test_toppra_preserves_real_object_array_inputs_and_snapshot_ownership():
    points = np.array([[0.0], [1.0]], dtype=object)
    trajectory = ToppraTrajectory(
        points,
        np.array([1.0], dtype=object),
        np.array([2.0], dtype=object),
        grid_size=25,
    )
    points[1, 0] = 2.0
    position, _, _ = trajectory.sample(
        np.array([0.0, trajectory.duration], dtype=object)
    )
    np.testing.assert_array_equal(position, [[0.0], [1.0]])
