"""Large spline coefficients must not overflow before motion units cancel."""

import warnings

import numpy as np
import pytest
from holistic_motion.trajectory import ToppraTrajectory
from holistic_motion.trajectory.toppra import _NaturalCubicPath


def _curved_points():
    # A five-waypoint regression with finite physical spline coefficients.
    # Its former sampler overflowed before applying the time-unit factor.
    rng = np.random.default_rng(40216)
    for index in range(27):
        points = rng.uniform(-0.4, 0.4, (3 + index % 3, 1 + index % 2))
    return points


@pytest.mark.parametrize("coordinate", [1e200, 1e300, 1e307])
@pytest.mark.parametrize("clock", [0.1, 1.0, 2.0])
@pytest.mark.parametrize("boundary", [(0.0, 0.0), (0.01, 0.02)])
@pytest.mark.parametrize("mixed_axes", [False, True])
def test_large_curved_sampling_restores_units_after_combining_motion(
    coordinate, clock, boundary, mixed_axes
):
    points = _curved_points()
    scales = np.array([coordinate])
    if mixed_axes:
        # Every moving axis is proportional, so chord-length knots are
        # unchanged by independent coordinate units; the last axis is static.
        points = np.c_[points, 0.3 * points, np.full_like(points, 0.125)]
        scales = np.array([coordinate, 1e-300, 1.0])
    velocity = np.arange(1, points.shape[1] + 1, dtype=float)
    acceleration = 2.0 * velocity
    options = {
        "grid_size": 21,
        "start_path_velocity": boundary[0],
        "end_path_velocity": boundary[1],
    }
    expected = ToppraTrajectory(points, velocity, acceleration, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trajectory = ToppraTrajectory(
            points * scales,
            (velocity * scales) * clock,
            ((acceleration * scales) * clock) * clock,
            **{
                **options,
                "start_path_velocity": boundary[0] * clock,
                "end_path_velocity": boundary[1] * clock,
            },
        )
        assert trajectory.duration * clock == pytest.approx(
            expected.duration, rel=2e-12
        )
        fractions = np.linspace(0.0037, 0.9961, 1001)
        for order, (actual, reference) in enumerate(
            zip(
                trajectory.sample(fractions * trajectory.duration),
                expected.sample(fractions * expected.duration),
            )
        ):
            assert np.isfinite(actual).all()
            normalized = actual / scales
            for _ in range(order):
                normalized = normalized / clock
            np.testing.assert_allclose(normalized, reference, rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("count", [2, 3, 5])
@pytest.mark.parametrize("coordinate", [1e200, 1e300, 1e307])
def test_large_spline_evaluation_keeps_physical_coefficients_and_all_orders(
    count, coordinate
):
    values = _curved_points()[:count]
    knots = np.r_[0.0, np.cumsum(np.abs(np.diff(values[:, 0])))]
    knots /= knots[-1]
    reference = _NaturalCubicPath(knots, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        path = _NaturalCubicPath(knots, values * coordinate)
        for name in ("a", "b", "c", "d"):
            np.testing.assert_allclose(
                getattr(path, name) / coordinate,
                getattr(reference, name),
                rtol=2e-13,
                atol=2e-13,
            )
        query = np.linspace(0.0, 1.0, 1001)
        actual = path.evaluate_all(query)
        expected = reference.evaluate_all(query)
        for order in range(3):
            assert np.isfinite(actual[order]).all()
            np.testing.assert_allclose(
                actual[order] / coordinate, expected[order], rtol=2e-12, atol=2e-12
            )
            np.testing.assert_allclose(
                path.evaluate(query, order=order), actual[order], rtol=0.0, atol=0.0
            )
        with pytest.raises(ValueError, match="order"):
            path.evaluate(query, order=3)


def test_unrepresentable_physical_derivatives_raise_validation_without_warning():
    rng = np.random.default_rng(40216)
    for index in range(159):
        points = rng.uniform(-0.4, 0.4, (3 + index % 3, 1 + index % 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="physical spline.*derivatives"):
            ToppraTrajectory(points * 1e307, [1e307], [2e307], grid_size=21)


@pytest.mark.parametrize("points", [[[0.0], [1.0]], [[0.0], [0.5], [1.0]]])
@pytest.mark.parametrize("clock", [1e-100, 1.0, 1e100])
@pytest.mark.parametrize("end_speed", [0.0, 1e-18, 0.01])
def test_terminal_queries_use_the_boundary_speed_and_last_acceleration(
    points, clock, end_speed
):
    trajectory = ToppraTrajectory(
        points,
        [clock],
        [2.0 * clock**2],
        grid_size=200,
        end_path_velocity=end_speed * clock,
    )
    # The actual end speed can be much smaller than the rounding error of
    # integrating the final deceleration over two subtracted timestamps.
    duration = trajectory.duration
    query = np.array([duration, 0.0, 2.0 * duration, duration])[::-1]
    _, velocity, acceleration = trajectory.sample(query)
    terminal = query >= duration
    np.testing.assert_allclose(
        velocity[terminal, 0], end_speed * clock, rtol=1e-14, atol=0.0
    )
    np.testing.assert_allclose(
        acceleration[terminal, 0],
        trajectory.result.path_accelerations[-1],
        rtol=1e-14,
        atol=0.0,
    )


@pytest.mark.parametrize("points", [[[1e16], [1.0]], [[1e16], [5e15], [1.0]]])
def test_terminal_position_preserves_a_small_final_waypoint(points):
    # Reconstructing the endpoint as the previous waypoint plus the rounded
    # difference loses the entire final coordinate.
    trajectory = ToppraTrajectory(points, [1e16], [2e16])
    _, positions, _, _ = trajectory.sample_uniform(65)
    np.testing.assert_array_equal(positions[-1], points[-1])
    clamped, *_ = trajectory.sample([2.0 * trajectory.duration])
    np.testing.assert_array_equal(clamped[-1], points[-1])


@pytest.mark.parametrize("end_speed", [0.0, 0.125])
@pytest.mark.parametrize(
    "curve,dof,scale", [(False, 1, 1e16), (True, 1, 1e16), (True, 8, 1e200)]
)
def test_samples_just_before_the_end_keep_the_remaining_motion(
    curve, dof, scale, end_speed
):
    # The parameter can round to 1 while the remaining displacement in
    # joint coordinates is still significant. For the symmetric cubic,
    # q(1 + z) / scale = -3*z + 4*z**3 on the last segment.
    points = np.full((3 if curve else 2, dof), 7.0)
    points[:, -1] = [0.0, scale, 0.0] if curve else [scale, 1.0]
    limits = np.full(dof, scale)
    trajectory = ToppraTrajectory(
        points, limits, 2.0 * limits, end_path_velocity=end_speed
    )
    end = trajectory.duration
    step = end - trajectory.result.times[-2]
    times = np.array([np.nextafter(end, 0.0), end - 1e-8 * end, end - 1e-4 * step])
    u = trajectory.result.path_accelerations[-1]
    dt = times - end
    z = dt * (end_speed + 0.5 * u * dt)
    rate = end_speed + u * dt
    if curve:
        slope = -3.0 + 12.0 * z**2
        expected = (
            z * (-3.0 + 4.0 * z**2) * scale,
            slope * rate * scale,
            (24.0 * z * rate**2 + slope * u) * scale,
        )
    else:
        expected = 1.0 - scale * z, -scale * rate, np.full_like(z, -scale * u)

    with np.errstate(all="raise"):
        values = trajectory.sample(np.r_[end, times, 0.0, times[0], 2.0 * end])
    single = trajectory.sample(times[0])
    pair = trajectory.sample([times[0], end])
    # Cross a sampling block boundary with every query anchored at the
    # endpoint. Repeated terminal rows must still return the exact waypoint.
    indices = np.resize([1, 2, 3, 0], 17001)
    packed = trajectory.sample(np.r_[end, times][indices])
    for order, (actual, target) in enumerate(zip(values, expected)):
        np.testing.assert_allclose(actual[1:4, -1], target, rtol=2e-14, atol=0.0)
        np.testing.assert_array_equal(actual[:, :-1], 7.0 if order == 0 else 0.0)
        np.testing.assert_array_equal(single[order][0], actual[1])
        assert pair[order].tobytes() == actual[[1, 0]].tobytes()
        assert packed[order].tobytes() == actual[indices].tobytes()
        np.testing.assert_array_equal(actual[-2], actual[1])
        np.testing.assert_array_equal(actual[-1], actual[0])


def test_remaining_distance_uses_the_local_time_unit_for_a_slow_stop():
    rate = 2e-162
    with np.errstate(all="raise"):
        trajectory = ToppraTrajectory(
            [[1e200], [0.0]], [1e200], [1e200], grid_size=2, start_path_velocity=rate
        )
        times = np.array(
            [np.nextafter(trajectory.duration, 0.0), trajectory.duration * (1.0 - 1e-5)]
        )
        q, v, _ = trajectory.sample(times)
        remaining = (trajectory.duration - times) / trajectory.duration
    np.testing.assert_allclose(q[:, 0], 1e200 * remaining**2, rtol=2e-14, atol=0.0)
    np.testing.assert_allclose(
        v[:, 0], (-1e200 * rate) * remaining, rtol=2e-14, atol=0.0
    )


def test_clustered_terminal_nodes_keep_their_own_position_and_acceleration():
    # The transition from the velocity cap to braking occurs inside this
    # cluster. Each node must still use its own outgoing interval.
    nodes = 1.0 - np.array([100, 10, 5, 3, 1, 0]) * 2.0**-47
    trajectory = ToppraTrajectory(
        [[1e16], [0.0]],
        [0.75e16],
        [2e16],
        gridpoints=np.r_[0.0, 0.75, nodes],
        start_path_velocity=0.75 - 1e-13,
        end_path_velocity=0.75 - 1e-13,
    )
    result = trajectory.result
    q, v, a = trajectory.sample(result.times[-len(nodes) :])
    changes = result.path_accelerations[-(len(nodes) - 1) :]
    assert changes[0] == 0.0 > changes[1] > changes[-1]
    np.testing.assert_array_equal(q[:, 0], (1.0 - nodes) * 1e16)
    np.testing.assert_array_equal(v[:, 0], -1e16 * result.path_speeds[-len(nodes) :])
    np.testing.assert_array_equal(a[:, 0], -1e16 * np.r_[changes, changes[-1]])


@pytest.mark.parametrize("unit", [2e-162, 1e-160])
@pytest.mark.parametrize("start,end", [(1, 1), (0, 1), (1, 0), (1, 2)])
def test_subnormal_squared_speeds_preserve_motion_within_one_interval(unit, start, end):
    # Squaring the elapsed time would overflow. At the smaller speed the
    # path acceleration can round to zero while the second joint still
    # has a representable acceleration.
    slope = np.array([1.0, 1e200])
    fractions = np.array([0.0, 0.125, 0.5, 0.75, 1.0])
    with np.errstate(all="raise"):
        trajectory = ToppraTrajectory(
            [[0.0, 0.0], slope],
            slope,
            slope,
            grid_size=2,
            start_path_velocity=start * unit,
            end_path_velocity=end * unit,
        )
        q, dq, ddq = trajectory.sample(fractions * trajectory.duration)
        midpoint = trajectory.sample([0.5 * trajectory.duration])
    for batch, single in zip((q, dq, ddq), midpoint):
        np.testing.assert_array_equal(batch[2], single[0])
    position = fractions * (2 * start + (end - start) * fractions) / (start + end)
    speed = unit * (start + (end - start) * fractions)
    acceleration = (end**2 - start**2) * (0.5 * slope[1] * unit) * unit
    np.testing.assert_allclose(q, position[:, None] * slope, rtol=2e-15, atol=0.0)
    np.testing.assert_allclose(dq, speed[:, None] * slope, rtol=2e-15, atol=0.0)
    np.testing.assert_allclose(ddq[:, 1], acceleration, rtol=2e-15, atol=0.0)
    np.testing.assert_array_equal(ddq[:, 0], trajectory.result.path_accelerations[0])


@pytest.mark.parametrize("clock", [1.0, 2.0**-600])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_short_first_chord_keeps_representable_joint_acceleration(clock, sign):
    # An affine three-waypoint spline. Its first interval is 2**-537
    # wide, so the unscaled acceleration strip overflows. At the slower
    # clock the path acceleration rounds to zero while q_s * u is finite.
    length = 2.0**505
    first = 2.0**-32
    velocity = length * clock
    acceleration = velocity * clock
    with np.errstate(all="raise"):
        trajectory = ToppraTrajectory(
            [[0.0], [sign * first], [sign * length]],
            [velocity],
            [acceleration],
            gridpoints=[0.0, 0.5, 1.0],
        )
        result = trajectory.result
        q, dq, ddq = trajectory.sample(result.times)
    assert trajectory.duration * clock == pytest.approx(2.0, rel=2e-14)
    np.testing.assert_allclose(
        q[:, 0] * sign, [0.0, first, length / 2, length], rtol=2e-14, atol=0.0
    )
    np.testing.assert_allclose(
        dq[:, 0] * sign / velocity, [0.0, 2.0**-268, 1.0, 0.0], rtol=2e-14, atol=0.0
    )
    np.testing.assert_allclose(
        ddq[:, 0] * sign / acceleration, [1.0, 1.0, -1.0, -1.0], rtol=2e-14, atol=0.0
    )


@pytest.mark.parametrize(
    "length,clock", [(2.0**507, 1.0), (2.0**600, 1.0), (2.0**507, 2.0**-784)]
)
def test_short_first_chord_retains_motion_between_timing_nodes(length, clock):
    first = 2.0**-36
    velocity = length * clock
    acceleration = velocity * clock
    trajectory = ToppraTrajectory(
        [[0.0], [first], [length]],
        [velocity],
        [acceleration],
        gridpoints=[0.0, 0.5, 1.0],
    )
    fraction = np.array([2.0**-32, 0.25, 0.5, 0.75])
    times = fraction * trajectory.result.times[1]
    # Constant acceleration from rest covers f**2 of the first chord.
    with np.errstate(all="raise"):
        q, dq, _ = trajectory.sample(times)
    np.testing.assert_allclose(q[:, 0] / first, fraction**2, rtol=2e-14, atol=0.0)
    np.testing.assert_allclose(dq[:, 0], acceleration * times, rtol=2e-14, atol=0.0)
    single = trajectory.sample(times[0])
    np.testing.assert_array_equal(single[0][0], q[0])
    np.testing.assert_array_equal(single[1][0], dq[0])


def test_short_first_chord_preserves_both_terms_of_curved_acceleration():
    length = 2.0**499
    points = [
        [0.0, 0.0],
        [2.0**-32, 0.0],
        [length, 0.0],
        [2 * length, length * 2.0**-28],
    ]
    grid = np.linspace(0.0, 1.0, 9)
    # The lateral acceleration at the midpoint is due to curvature.
    # Use equal geometries with two clocks so the spline is unchanged.
    reference = ToppraTrajectory(points, [length] * 2, [length] * 2, gridpoints=grid)
    clock = 2.0**-600
    velocity = length * clock
    acceleration = velocity * clock
    slow = ToppraTrajectory(points, [velocity] * 2, [acceleration] * 2, gridpoints=grid)
    times = reference.result.times[2:]
    expected = reference.sample(times)[2] / length
    assert np.max(np.abs(expected[:, 1])) > 1e-9
    with np.errstate(all="raise"):
        actual = slow.sample(times / clock)[2] / acceleration
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-23)


def test_slow_final_interval_preserves_earlier_samples_on_a_curved_path():
    # The last segment starts from rest at s = 8/9. In local coordinates
    # its cubic is -6 + 5*d + 54*d**2 - 162*d**3.
    points = np.array([[0.0], [1.0], [-6.0], [-5.0]]) * 1e200
    limits = ([2e201], [1e200])
    reference = ToppraTrajectory(points, *limits, grid_size=4, end_path_velocity=0.001)
    times = reference.result.times
    prefix = 0.5 * (times[:-2] + times[1:-1])
    with np.errstate(all="raise"):
        trajectory = ToppraTrajectory(
            points, *limits, grid_size=4, end_path_velocity=1e-160
        )
        assert trajectory.result.path_speeds[-2] == 0.0
        midpoint = 0.5 * sum(trajectory.result.times[-2:])
        samples = trajectory.sample(np.r_[prefix, midpoint])
    for actual, expected in zip(samples, reference.sample(prefix)):
        np.testing.assert_array_equal(actual[:-1], expected)
    d = 0.25 / 9.0
    position = -6.0 + d * (5.0 + d * (54.0 - 162.0 * d))
    slope = 5.0 + d * (108.0 - 486.0 * d)
    curvature = 108.0 - 972.0 * d
    q, dq, ddq = (value[-1, 0] for value in samples)
    assert q / 1e200 == pytest.approx(position, rel=2e-14)
    assert dq / 1e40 == pytest.approx(0.5 * slope, rel=2e-14)
    assert ddq / 1e-120 == pytest.approx(0.25 * curvature + 4.5 * slope, rel=2e-14)


@pytest.mark.parametrize(
    "length, count", [(1.0, 3), (1.0, 33), (2.0, 33), (1e140, 33), (1e307, 33)]
)
def test_signed_acceleration_at_the_largest_finite_limit(length, count):
    # Accelerate to the midpoint, then brake. The exact joint acceleration
    # is the signed limit even if restoring time units rounds it to infinity.
    largest = np.finfo(float).max
    with np.errstate(all="raise"):
        trajectory = ToppraTrajectory(
            [[0.0], [-length]], [largest], [largest], grid_size=count
        )
        result = trajectory.result
        q, dq, ddq = trajectory.sample(result.times)
    rate = np.sqrt(largest / length)
    assert result.duration * rate == pytest.approx(2.0, rel=1e-14)
    assert np.isfinite([q, dq, ddq]).all()
    np.testing.assert_allclose(
        result.path_speeds / rate,
        np.sqrt(2.0 * np.minimum(result.gridpoints, 1.0 - result.gridpoints)),
        rtol=1e-14,
    )
    sign = np.where(result.gridpoints < 0.5, -1.0, 1.0)
    np.testing.assert_allclose(ddq[:, 0] / largest, sign, rtol=1e-14)
    np.testing.assert_allclose(
        result.path_accelerations / (largest / length), -sign[:-1], rtol=1e-14
    )


@pytest.mark.parametrize("length, count", [(4.0, 3), (1e306, 5)])
def test_sparse_curve_with_tiny_motion_and_largest_acceleration(length, count):
    largest = np.finfo(float).max
    rate = np.sqrt(largest / length)
    curve = np.array([[0.0, 0.0], [0.4, 0.1], [1.0, 0.0]])
    reference = ToppraTrajectory(curve, [rate] * 2, [1.0] * 2, grid_size=count)
    points = np.zeros((3, 12))
    points[:, [4, 7]] = curve * length
    points[:, 2] = [0.0, 1e-317, 2e-317]
    with np.errstate(all="raise"):
        trajectory = ToppraTrajectory(
            points, [largest] * 12, [largest] * 12, grid_size=count
        )
        q, dq, ddq = trajectory.sample(trajectory.result.times)
    assert np.isfinite([q, dq, ddq]).all()
    assert trajectory.duration * rate == pytest.approx(reference.duration, rel=1e-13)
    expected = reference.sample(reference.result.times)
    for actual, target, unit in zip(
        (q, dq, ddq), expected, (length, length * rate, largest)
    ):
        np.testing.assert_allclose(
            actual[:, [4, 7]] / unit, target, rtol=1e-12, atol=1e-13
        )


def test_largest_velocity_uses_the_prescribed_speed_with_boundary_rounding():
    largest = np.finfo(float).max
    # The next float lies within the boundary feasibility tolerance, but
    # its product with the physical slope is just outside the float range.
    speed = np.nextafter(2.0, np.inf)
    with np.errstate(all="raise"):
        trajectory = ToppraTrajectory(
            [[0.0], [-0.5 * largest]],
            [largest],
            [largest],
            start_path_velocity=speed,
            end_path_velocity=speed,
            grid_size=33,
        )
        _, velocity, _ = trajectory.sample([0.0, trajectory.duration])
    np.testing.assert_array_equal(trajectory.result.path_speeds[[0, -1]], speed)
    np.testing.assert_array_equal(velocity, -largest)


@pytest.mark.parametrize("length, speed", [(0.75, 0.0), (1.0, 1e154)])
def test_actual_overflow_of_path_acceleration_or_squared_speed_is_rejected(
    length, speed
):
    largest = np.finfo(float).max
    with np.errstate(all="raise"), pytest.raises(ValueError, match="finite"):
        ToppraTrajectory(
            [[0.0], [length]],
            [largest],
            [largest],
            grid_size=3,
            start_path_velocity=speed,
            end_path_velocity=speed,
        )
