"""Overflowing normalized limits must retain their finite physical ratios."""

import warnings

import numpy as np
import pytest
from holistic_motion.trajectory import ToppraTrajectory


@pytest.mark.parametrize("velocity", [1.0, np.finfo(float).max])
def test_smallest_moving_joint_can_still_limit_a_line(velocity):
    # Dividing the second slope by twice the interval width rounds it
    # to zero. Its acceleration limit still requires |u| <= 1.
    smallest = np.nextafter(0.0, 1.0)
    path = ([[0.0, 0.0], [1.0, smallest]], [20.0, velocity], [20.0, smallest])
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="start velocity cannot reach"):
            ToppraTrajectory(*path, grid_size=2, end_path_velocity=2.0)
        trajectory = ToppraTrajectory(*path, grid_size=2, end_path_velocity=1.0)
        q, dq, ddq = trajectory.sample(
            [0.0, 0.5 * trajectory.duration, trajectory.duration]
        )
    np.testing.assert_array_equal(q[:, 0], [0.0, 0.25, 1.0])
    np.testing.assert_array_equal(dq[:, 0], [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(ddq[:, 0], 0.5)
    np.testing.assert_array_equal(q[-1], path[0][-1])
    np.testing.assert_array_equal(dq[-1], path[0][-1])
    np.testing.assert_array_equal(trajectory.max_velocity, path[1])
    np.testing.assert_array_equal(trajectory.max_acceleration, path[2])


@pytest.mark.parametrize("dof", [2, 12])
@pytest.mark.parametrize("coordinate", [1.0, 1e300])
def test_subnormal_motion_and_limits_keep_the_same_curve_timing(dof, coordinate):
    # Only the first joint affects the rounded chord lengths. Scaling
    # the second joint and both its limits leaves the timing unchanged.
    points = np.zeros((3, dof))
    points[:, 0] = [0.0, 0.5 * coordinate, coordinate]
    points[:, 1] = np.array([0.0, -2.0, 1.0]) * (2.0**-180)
    velocity, acceleration = np.ones(dof), np.ones(dof)
    velocity[:2] = [4.0 * coordinate, 3.0 * 2.0**-180]
    acceleration[:2] = [10.0 * coordinate, 2.0**-180]
    options = {
        "grid_size": 17,
        "start_path_velocity": 0.01,
        "end_path_velocity": 0.015,
    }
    reference = ToppraTrajectory(points, velocity, acceleration, **options)
    unit = np.ones(dof)
    unit[1] = 2.0**-894
    inputs = (points * unit, velocity * unit, acceleration * unit)
    for value in inputs:
        value.setflags(write=False)
    with np.errstate(all="raise"):
        actual = ToppraTrajectory(*inputs, **options)
        query = np.linspace(0.0, 1.0, 257)
        samples = actual.sample(query * actual.duration)
    for stored, original in zip(
        (actual.waypoints, actual.max_velocity, actual.max_acceleration), inputs
    ):
        assert not stored.flags.writeable
        assert not np.shares_memory(stored, original)
        np.testing.assert_array_equal(stored, original)
    np.testing.assert_allclose(actual.result.times, reference.result.times, rtol=2e-13)
    np.testing.assert_allclose(
        actual.result.path_speeds, reference.result.path_speeds, rtol=2e-13
    )
    for observed, expected in zip(
        samples, reference.sample(query * reference.duration)
    ):
        np.testing.assert_allclose(
            observed, expected * unit, rtol=2e-12, atol=np.nextafter(0.0, 1.0)
        )


@pytest.mark.parametrize("coordinate", [1e306, 4e306, 1e307])
@pytest.mark.parametrize("clock", [1e-120, 1e-8, 0.1, 1.0, 2.0])
@pytest.mark.parametrize("at_rest", [False, True])
def test_large_normalized_limits_keep_every_joint_acceleration_constraint(
    coordinate, clock, at_rest
):
    points = np.array(
        [
            [-0.24580157500195576, 0.07696346259939685],
            [-0.17772220141070655, 0.11103528961462661],
            [0.17184162792972796, -0.15586459956318222],
        ]
    )
    velocity = np.array([1.173446497409783, 0.8577734524515942])
    acceleration = np.array([2.3731630871303775, 2.0305484347475384])
    start, end = (0.0, 0.0) if at_rest else (0.001161675716771791, 0.005274033871900206)
    options = {"grid_size": 65, "start_path_velocity": start, "end_path_velocity": end}
    reference = ToppraTrajectory(points, velocity, acceleration, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trajectory = ToppraTrajectory(
            points * coordinate,
            (velocity * coordinate) * clock,
            ((acceleration * coordinate) * clock) * clock,
            **{
                **options,
                "start_path_velocity": start * clock,
                "end_path_velocity": end * clock,
            },
        )
        assert trajectory.duration * clock == pytest.approx(
            reference.duration, rel=2e-12
        )
        fractions = np.linspace(0.0037, 0.9961, 1001)
        expected = reference.sample(fractions * reference.duration)
        actual = trajectory.sample(fractions * trajectory.duration)
        normalized = []
        for order, (value, target) in enumerate(zip(actual, expected)):
            assert np.isfinite(value).all()
            value = value / coordinate
            for _ in range(order):
                value = value / clock
            normalized.append(value)
            np.testing.assert_allclose(value, target, rtol=2e-10, atol=2e-11)
        assert np.all(abs(normalized[1]) <= velocity * (1.0 + 2e-10))
        assert np.all(abs(normalized[2]) <= acceleration * (1.0 + 2e-10))


@pytest.mark.parametrize(
    "coordinate,grid_size", [(1e306, 32), (1e307, 32), (1e307, 200), (1e307, 2000)]
)
@pytest.mark.parametrize("clock", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("end_speed", [0.0, 0.2])
@pytest.mark.parametrize("inactive_axis", [False, True])
def test_finite_motion_survives_unrepresentable_unscaled_interval_coefficients(
    coordinate, grid_size, clock, end_speed, inactive_axis
):
    # Velocity limits fix the interior speeds. Ordinary physical acceleration
    # is effectively unbounded on this huge straight path, even though the
    # unscaled path-acceleration coefficients overflow on a fine grid.
    points = np.array([[0.0], [1.0]])
    velocity, acceleration = np.ones(1), np.array([1e20])
    if inactive_axis:
        points = np.c_[points, np.zeros(2)]
        velocity = np.r_[velocity, 1.0]
        acceleration = np.r_[acceleration, 1.0]
    reference = ToppraTrajectory(
        points, velocity, acceleration, grid_size=grid_size, end_path_velocity=end_speed
    )
    physical_velocity = np.full(points.shape[1], clock)
    physical_acceleration = np.full(points.shape[1], clock**2)
    if inactive_axis:
        physical_velocity[-1] = 1e-300 * clock
        physical_acceleration[-1] = 1e-300 * clock**2
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trajectory = ToppraTrajectory(
            points * coordinate,
            physical_velocity,
            physical_acceleration,
            grid_size=grid_size,
            end_path_velocity=(end_speed / coordinate) * clock,
        )
        assert (trajectory.duration / coordinate) * clock == pytest.approx(
            reference.duration, rel=2e-12
        )
        midpoint_fractions = (
            reference.result.times[:-1] + 0.5 * np.diff(reference.result.times)
        ) / reference.duration
        fractions = np.r_[np.linspace(0.0037, 0.9961, 101), midpoint_fractions]
        actual = trajectory.sample(fractions * trajectory.duration)
        expected = reference.sample(fractions * reference.duration)
        normalized = [
            actual[0] / coordinate,
            actual[1] / clock,
            ((actual[2] / clock) / clock) * coordinate,
        ]
        for value, target in zip(normalized, expected):
            assert np.isfinite(value).all()
            np.testing.assert_allclose(value, target, rtol=2e-9, atol=2e-10)
        assert np.all(abs(actual[1]) <= physical_velocity * (1 + 2e-10))
        assert np.all(abs(actual[2]) <= physical_acceleration * (1 + 2e-10))


@pytest.mark.parametrize("factor", [0.5, 0.9, 1.0])
@pytest.mark.parametrize(
    "grid", [[0.0, 0.25, 0.75, 1.0], [0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0]]
)
@pytest.mark.parametrize("boundary", [(0.0, 0.0), (0.01, 0.02)])
def test_bernstein_controls_may_exceed_range_while_the_curve_remains_finite(
    factor, grid, boundary
):
    # In the middle segment the first derivative has Bernstein controls
    # [0.88, 1.08, 0.88], but its true maximum is only 0.98. Chords are
    # proportional to [0.25, 0.5, 0.25], giving these exact spline knots.
    x = np.array([0.0, 0.20333333333333334, 0.6766666666666666, 0.88])
    lengths = 1.2 * np.array([0.25, 0.5, 0.25])
    y = np.r_[0.0, np.cumsum(np.sqrt(lengths**2 - np.diff(x) ** 2))]
    points = np.c_[x, y]
    options = {
        "gridpoints": grid,
        "start_path_velocity": boundary[0],
        "end_path_velocity": boundary[1],
    }
    reference = ToppraTrajectory(points, [0.2, 0.2], [0.2, 0.2], **options)
    scale = factor * np.finfo(float).max
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trajectory = ToppraTrajectory(
            points * scale, [0.2 * scale] * 2, [0.2 * scale] * 2, **options
        )
        assert trajectory.duration == pytest.approx(reference.duration, rel=2e-12)
        fractions = np.linspace(0.0037, 0.9961, 1001)
        for actual, expected in zip(
            trajectory.sample(fractions * trajectory.duration),
            reference.sample(fractions * reference.duration),
        ):
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual / scale, expected, rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("coordinate", [1.0, 1e307])
@pytest.mark.parametrize("second_limit", [1.8, 1e307])
def test_nonbinding_acceleration_ratios_may_exceed_float_range(
    coordinate, second_limit
):
    # The second joint may still constrain the motion. Preserve its bound
    # even when another joint would allow any finite squared path speed.
    points = np.array([[0.0, 0.0], [0.25, 0.2], [1.0, -0.2]])
    velocity = [1.0, 0.7]
    acceleration = np.array([1e307, second_limit])
    reference = ToppraTrajectory(
        points,
        velocity,
        np.minimum(acceleration, 1e6),
        grid_size=29,
        end_path_velocity=0.025,
    )
    with np.errstate(over="raise", invalid="raise"):
        actual = ToppraTrajectory(
            points * coordinate,
            velocity,
            acceleration / coordinate,
            grid_size=29,
            end_path_velocity=0.025 / coordinate,
        )
        assert actual.duration / coordinate == pytest.approx(
            reference.duration, rel=2e-12
        )
        fractions = np.linspace(0.001, 0.999, 127)
        q, dq, ddq = actual.sample(fractions * actual.duration)
        expected = reference.sample(fractions * reference.duration)
        for value, target in zip((q / coordinate, dq, ddq * coordinate), expected):
            np.testing.assert_allclose(value, target, rtol=2e-10, atol=1e-11)


@pytest.mark.parametrize("velocity,acceleration", [(1e-160, 1.0), (1.0, 1e-280)])
def test_one_tight_limit_requires_a_change_of_speed_units(velocity, acceleration):
    points = [[0.0, 0.0], [0.5, 0.125], [1.0, 0.0]]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        trajectory = ToppraTrajectory(
            points, [velocity, 1.0], [acceleration, 1.0], grid_size=129
        )
        _, dq, ddq = trajectory.sample(np.linspace(0.0, trajectory.duration, 655))
        peak = np.max(np.abs(dq[:, 0])) / velocity
        peak_acceleration = np.max(np.abs(ddq[:, 0])) / acceleration
    assert max(peak, peak_acceleration) == pytest.approx(1.0, rel=1e-10)


def test_blocked_controls_match_the_full_grid_on_a_nonuniform_curve(monkeypatch):
    rng = np.random.default_rng(1823)
    points = rng.normal(size=(12, 17)).cumsum(axis=0)
    limits = rng.uniform(0.5, 2.0, size=(2, 17))
    grid = np.linspace(0.0, 1.0, 1009) ** 1.25
    original = ToppraTrajectory._bernstein_controls
    lengths = []

    def observe(trajectory, first, second, ds, **kwargs):
        lengths.append(len(ds))
        return original(trajectory, first, second, ds, **kwargs)

    monkeypatch.setattr(ToppraTrajectory, "_bernstein_controls", observe)
    blocked = ToppraTrajectory(points, *limits, gridpoints=grid).result
    assert len(lengths) > 1 and sum(lengths) == len(blocked.times) - 1

    monkeypatch.setattr(
        ToppraTrajectory, "_unscaled_curve_constraints", lambda *args: None
    )
    full = ToppraTrajectory(points, *limits, gridpoints=grid).result
    for key in ("gridpoints", "times", "path_speeds", "path_accelerations"):
        np.testing.assert_array_equal(getattr(blocked, key), getattr(full, key))
