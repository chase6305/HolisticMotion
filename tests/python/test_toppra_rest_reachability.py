"""The rest-bound specialization agrees with the general interval solver."""

import numpy as np
import pytest
from holistic_motion.trajectory import ToppraTrajectory, toppra
from holistic_motion.trajectory.toppra import _projection_caps, _velocity_profile
from toppra_reference import solve_intervals


class _GeneralTrajectory(ToppraTrajectory):
    _solve_intervals = staticmethod(solve_intervals)


@pytest.mark.parametrize("seed,dof,count", [(19, 1, 3), (57, 2, 4), (81, 7, 12)])
@pytest.mark.parametrize("grid_kind", ["uniform", "clustered", "default"])
@pytest.mark.parametrize("coordinate,clock", [(1.0, 1.0), (1e200, 1e-80), (1e-6, 1e6)])
@pytest.mark.parametrize("start_speed", [0.0, 0.01])
@pytest.mark.parametrize("end_speed", [0.0, 0.001])
def test_rest_solver_matches_general_controllable_intervals(
    seed, dof, count, grid_kind, coordinate, clock, start_speed, end_speed
):
    generator = np.random.default_rng(seed)
    points = generator.normal(size=(count, dof))
    if dof > 1:
        points[:, -1] = 0.4
    velocity = generator.uniform(0.8, 1.5, dof)
    acceleration = generator.uniform(2.0, 4.0, dof)
    options = {
        "start_path_velocity": start_speed * clock,
        "end_path_velocity": end_speed * clock,
        "grid_size": 65,
    }
    if grid_kind == "uniform":
        options["gridpoints"] = np.linspace(0.0, 1.0, 65)
    elif grid_kind == "clustered":
        options["gridpoints"] = np.r_[
            0.0, np.geomspace(1e-7, 0.49, 24), 1.0 - np.geomspace(0.49, 1e-7, 24), 1.0
        ]
    arguments = (
        points * coordinate,
        (velocity * coordinate) * clock,
        ((acceleration * coordinate) * clock) * clock,
    )
    actual = ToppraTrajectory(*arguments, **options)
    reference = _GeneralTrajectory(*arguments, **options)
    np.testing.assert_array_equal(actual.result.gridpoints, reference.result.gridpoints)
    np.testing.assert_allclose(
        actual.result.path_speeds / clock,
        reference.result.path_speeds / clock,
        rtol=2e-10,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        actual.result.times * clock,
        reference.result.times * clock,
        rtol=2e-10,
        atol=2e-12,
    )
    assert actual.result.path_speeds[0] == pytest.approx(
        start_speed * clock, rel=4.0 * np.finfo(float).eps, abs=0.0
    )
    assert actual.result.path_speeds[-1] == pytest.approx(
        end_speed * clock, rel=4.0 * np.finfo(float).eps, abs=0.0
    )
    fractions = np.linspace(0.0037, 0.9961, 301)
    motion = actual.sample(fractions * actual.duration)
    expected = reference.sample(fractions * reference.duration)
    for order, (value, target) in enumerate(zip(motion, expected)):
        value, target = value / coordinate, target / coordinate
        for _ in range(order):
            value, target = value / clock, target / clock
        np.testing.assert_allclose(value, target, rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize(
    "end_speed",
    [0.125, np.nextafter(0.5, 0.0), 0.5, np.nextafter(0.5, 1.0), 0.75, 1.0],
)
@pytest.mark.parametrize("nodes", [17, 257])
def test_moving_boundary_matches_full_solve_at_the_rest_threshold(end_speed, nodes):
    # Across the unit path, x can increase by 2 * 0.125. An end speed above
    # 0.5 needs a positive lower bound all the way back to the first node.
    args = ([[0.0], [0.5], [1.0]], [1.0], [0.125])
    options = {
        "start_path_velocity": end_speed,
        "end_path_velocity": end_speed,
        "gridpoints": np.linspace(0.0, 1.0, nodes),
    }
    actual = ToppraTrajectory(*args, **options).result
    expected = _GeneralTrajectory(*args, **options).result
    for name in ("path_speeds", "path_accelerations", "times"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    if end_speed > 0.5 + 1e-12:
        options["start_path_velocity"] = 0.0
        with pytest.raises(ValueError, match="start velocity cannot reach"):
            ToppraTrajectory(*args, **options)


def test_moving_suffix_checks_positive_and_zero_coefficients():
    # At y = 1/2, x + y <= 1 tightens the final incoming speed.
    # The last strip constrains y alone, including its feasibility tolerance.
    b = np.tile([256.0, 128.0, 128.0], (256, 1))
    a = -b
    a[-1, 1:] = 1.0, 0.0
    b[-1, 1:] = 1.0, np.nextafter(2.0, np.inf)
    inverse_cap = np.full(len(a), 0.25)
    projected = _projection_caps(a, b, inverse_cap)
    args = a, b, inverse_cap, projected, 0.0, 0.5
    actual = ToppraTrajectory._solve_intervals(*args)
    assert actual[-2] == 0.5
    np.testing.assert_array_equal(actual, solve_intervals(*args))

    b[-1, -1] = 2.0 + 1e-8
    projected = _projection_caps(a, b, inverse_cap)
    for solve in (solve_intervals, ToppraTrajectory._solve_intervals):
        with pytest.raises(ValueError, match="infeasible near gridpoint 255"):
            solve(a, b, inverse_cap, projected, 0.0, 0.5)


def test_moving_suffix_reconciles_roundoff_before_propagating_tighter_caps():
    # With 81 steps left, x must be at least 1/2 - 81/256. The vertical
    # strip puts its upper bound just below this value.
    b = np.tile([256.0, 128.0], (256, 1))
    a = -b
    a[175, 1] = np.nextafter(256.0 / 47.0, np.inf)
    b[175, 1] = 0.0
    inverse_cap = np.full(len(a), 0.25)
    projected = _projection_caps(a, b, inverse_cap)
    args = a, b, inverse_cap, projected, 0.0, 0.5
    actual = ToppraTrajectory._solve_intervals(*args)
    assert actual[175] == 47.0 / 256.0
    np.testing.assert_array_equal(actual, solve_intervals(*args))


def test_moving_suffix_continues_when_rest_is_still_out_of_reach():
    # The 12 final intervals allow much faster acceleration than the
    # preceding intervals. A positive minimum extends to the first node.
    b = np.full((256, 1), 2048.0)
    b[-12:] = 128.0
    a = -b
    inverse_cap = np.full(len(a), 0.25)
    projected = _projection_caps(a, b, inverse_cap)
    args = a, b, inverse_cap, projected, 0.5, 0.5
    np.testing.assert_array_equal(
        ToppraTrajectory._solve_intervals(*args), solve_intervals(*args)
    )
    with pytest.raises(ValueError, match="start velocity cannot reach"):
        ToppraTrajectory._solve_intervals(a, b, inverse_cap, projected, 0.0, 0.5)


def test_independent_velocity_caps_round_only_the_incoming_side():
    eps = np.finfo(float).eps
    inverse_cap = np.array([1.0, 0.5, 0.5 + eps, 0.5 - eps, 1.0, 2.0])
    b = np.tile(inverse_cap[:, None], (1, 3)) * 0.25
    a = b * np.array([-1.0, 0.0, 1.0])
    expected = solve_intervals(
        a, b, inverse_cap, _projection_caps(a, b, inverse_cap), 1.0, 0.5
    )
    actual = _velocity_profile(a, b, inverse_cap, 1.0, 0.5)
    np.testing.assert_array_equal(actual, expected)
    assert actual[1] > 1.0
    assert actual[2] == 1.0 / inverse_cap[2]


def test_velocity_shortcut_checks_all_blocks_and_both_boundaries():
    a = np.full((129, 129), 0.1)
    b, inverse_cap = a.copy(), np.ones(len(a))
    assert _velocity_profile(a, b, inverse_cap, 0.0, 0.25) is not None
    for start, end in [(1.01, 0.0), (0.0, 1.01)]:
        assert _velocity_profile(a, b, inverse_cap, start, end) is None
    for values in (a, b):
        values[-1, -1] = 2.0
        assert _velocity_profile(a, b, inverse_cap, 0.0, 0.25) is None
        values[-1, -1] = 0.1
    inverse_cap[-1] = 0.0
    assert _velocity_profile(a, b, inverse_cap, 0.0, 0.25) is None


def test_loose_strips_must_have_slack_in_every_interval():
    inverse_cap = np.ones(129)
    a = np.full((129, 129), -0.25)
    b = -a
    # Only the last block has these restrictions. Include both signs of
    # a and a separate y bound just outside the screening threshold.
    above = np.nextafter(0.25, np.inf)
    a[-1, 1:3] = -above, above
    b[-1, -1] = above
    np.testing.assert_array_equal(
        toppra._limiting_strips(a, b, inverse_cap), [1, 2, 128]
    )
    inverse_cap[-1] = 0.0
    assert toppra._limiting_strips(a, b, inverse_cap) is None


@pytest.mark.parametrize("end", [0.0, 0.125, np.nextafter(0.5, 1.0)])
def test_screened_acceleration_preserves_the_limiting_joint_velocity(monkeypatch, end):
    # Only the first joint constrains acceleration. The last joint has
    # a loose acceleration bound but limits the path speed to 0.5.
    args = (np.outer([0.0, 0.5, 1.0], [1.0, 1.0, 3.0]), [10.0, 10.0, 1.5])
    options = {"grid_size": 33, "start_path_velocity": 0.25, "end_path_velocity": end}
    acceleration = [2.0, 1e12, 1e12]
    with monkeypatch.context() as context:
        context.setattr(toppra, "_limiting_strips", lambda *args: None)
        expected = ToppraTrajectory(*args, acceleration, **options)
    solve = ToppraTrajectory._solve_intervals
    widths = []

    def observe(a, *args):
        widths.append(a.shape[1])
        return solve(a, *args)

    monkeypatch.setattr(ToppraTrajectory, "_solve_intervals", staticmethod(observe))
    actual = ToppraTrajectory(*args, acceleration, **options)
    assert widths == [3]
    assert actual.result.path_speeds[16] == 0.5
    for name in ("path_speeds", "path_accelerations", "times"):
        np.testing.assert_array_equal(
            getattr(actual.result, name), getattr(expected.result, name)
        )


def test_all_loose_strips_retain_the_moving_boundary_feasibility_check():
    args = ([[0.0], [0.5], [1.0]], [0.5], [1e12])
    near = np.nextafter(0.5, 1.0)
    trajectory = ToppraTrajectory(*args, end_path_velocity=near, grid_size=33)
    assert trajectory.result.path_speeds[-1] == near
    with pytest.raises(ValueError, match="infeasible near gridpoint"):
        ToppraTrajectory(*args, end_path_velocity=0.5 + 5e-12, grid_size=33)


def test_turnaround_uses_one_oriented_strip_per_control_and_moving_joint(monkeypatch):
    # At s = 0, 1/2, 1 the first joint has slopes (3, 0, -3) and
    # curvatures (0, -12, 0). The second traces the reflected path
    # with double the limits. The last joint stays still.
    recorded = []
    solve = ToppraTrajectory._solve_intervals

    def observe(a, b, inverse_cap, projected, start_x, end_x):
        recorded.append((a, b, inverse_cap))
        return solve(a, b, inverse_cap, projected, start_x, end_x)

    monkeypatch.setattr(ToppraTrajectory, "_solve_intervals", staticmethod(observe))
    trajectory = ToppraTrajectory(
        [[0.0, 0.0, 1.0], [1.0, -1.0, 1.0], [0.0, 0.0, 1.0]],
        [1.0, 2.0, 1.0],
        [1.0, 2.0, 1.0],
        gridpoints=[0.0, 0.5, 1.0],
    )
    ((a, b, inverse_cap),) = recorded
    np.testing.assert_array_equal(
        a, [[-3.0, -1.5, -9.0, -4.5, 0.0, 0.0], [12.0, 6.0, -3.0, -1.5, -3.0, -1.5]]
    )
    np.testing.assert_array_equal(
        b, [[3.0, 1.5, 3.0, 1.5, 12.0, 6.0], [0.0, 0.0, 9.0, 4.5, 3.0, 1.5]]
    )
    np.testing.assert_array_equal(inverse_cap, [9.0, 9.0])
    np.testing.assert_allclose(
        trajectory.result.path_speeds, [0.0, np.sqrt(1.0 / 12.0), 0.0]
    )


def test_moving_boundary_checks_forward_feasibility_on_the_rest_prefix():
    # x + y <= 1 permits rest at the first two nodes. The start passes the
    # initial relative tolerance, but no nonnegative y can follow it.
    a = np.array([[1.0], [0.0]])
    b = np.ones_like(a)
    inverse_cap = np.ones(2)
    projected = _projection_caps(a, b, inverse_cap)
    for solve in (solve_intervals, ToppraTrajectory._solve_intervals):
        with pytest.raises(RuntimeError, match="forward pass failed at gridpoint 0"):
            solve(a, b, inverse_cap, projected, 1.0 + 5e-13, 0.25)


def test_moving_boundary_checks_lower_bounds_before_clamping_the_step():
    # The small negative y coefficient magnifies a tolerable discrepancy in x.
    # A greedy upper-bound step alone would accept the prescribed end speed.
    a = np.array([[-1.0]])
    b = np.array([[1e-4]])
    inverse_cap = np.array([0.5])
    projected = _projection_caps(a, b, inverse_cap)
    end = 0.25
    start = 1.0 + 1e-4 * end
    for solve in (solve_intervals, ToppraTrajectory._solve_intervals):
        np.testing.assert_array_equal(
            solve(a, b, inverse_cap, projected, start, end), [start, end]
        )
        with pytest.raises(RuntimeError, match="forward pass failed at gridpoint 0"):
            solve(a, b, inverse_cap, projected, start + 5e-13, end)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_infinite_required_lower_or_negative_upper_bound_is_infeasible(sign):
    # A tiny b amplifies the accepted start tolerance into an infinite
    # lower or negative infinite upper bound on the next squared speed.
    a, b, inverse_cap = np.array([[sign]]), np.array([[1e-322]]), np.array([0.5])
    projected = _projection_caps(a, b, inverse_cap)
    with np.errstate(over="ignore", invalid="raise"):
        solve = ToppraTrajectory._solve_intervals
        np.testing.assert_array_equal(
            solve(a, b, inverse_cap, projected, 1.0, 0.25), [1.0, 0.25]
        )
        with pytest.raises(RuntimeError, match="forward pass failed at gridpoint 0"):
            solve(a, b, inverse_cap, projected, 1.0 + 5e-13, 0.25)


@pytest.mark.parametrize("velocity", [False, True])
def test_nonfinite_interval_products_fail_validation(velocity):
    a = np.array([[0.0 if velocity else -1e308]])
    inverse_cap = np.array([1e308 if velocity else 0.0])
    with (
        np.errstate(over="ignore", invalid="raise"),
        pytest.raises(RuntimeError, match="violates interval constraints"),
    ):
        ToppraTrajectory._validate_speed_profile(
            a, -a, inverse_cap, np.array([2.0, 2.0])
        )


@pytest.mark.parametrize("end_x", [0.0, 0.125])
def test_exact_stop_invalidates_the_next_predicted_transition(end_x):
    # The first constraint x+y <= 1 forces y=0. The next interval
    # must accelerate from rest even though its predicted input was 1.
    a = np.array([[1.0], [-1.0], [-1.0], [-1.0], [-1.0]])
    b = np.ones_like(a)
    inverse_cap = np.array([1.0, 0.5, 0.25, 0.25, 0.5])
    projected = _projection_caps(a, b, inverse_cap)
    args = a, b, inverse_cap, projected, 1.0, end_x
    actual = ToppraTrajectory._solve_intervals(*args)
    assert actual[1] == 0.0
    np.testing.assert_array_equal(actual, solve_intervals(*args))


def test_repeated_stops_and_changing_caps_across_transition_batches():
    # Start with repeated stops. After each stop, |32(y - x)| <= 1
    # lets the trajectory reach x = 1/4 before the next x + y <= 1/4.
    count, width = 1201, 48
    generator = np.random.default_rng(487)
    inverse_cap = np.exp2(generator.integers(-6, 3, count))
    b = generator.uniform(0.25, 1.25, (count, width))
    b[:195] = 32.0
    inverse_cap[:195] = 0.25
    a = -b
    stops = np.arange(8, 195, 13)
    a[stops] = b[stops] = 4.0
    inverse_cap[stops] = 4.0

    # The remaining caps produce scattered changes in both directions.
    # Include masked rows among them and finish with nonzero speed.
    a[::3, 0] = 0.25
    b[::3, 0] = 0.0
    inverse_cap[-1] = 1.0
    projected = _projection_caps(a, b, inverse_cap)
    args = a, b, inverse_cap, projected, 0.0, 0.125
    actual = ToppraTrajectory._solve_intervals(*args)
    np.testing.assert_array_equal(actual[stops + 1], 0.0)
    np.testing.assert_array_equal(actual, solve_intervals(*args))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("end_x", [0.0, 0.03125])
@pytest.mark.parametrize("intermediate_caps", [False, True])
def test_long_ramps_correct_changed_active_strips(reverse, end_x, intermediate_caps):
    # The last strip is tightest at rest. As the squared speed builds,
    # the other strips take over. Remove the last y coefficient periodically
    # to force additional switches, including at the first interval.
    b = np.tile([250.0, 400.0, 450.0], (529, 1))
    a = -b + [1.5, 1.0, 0.95]
    if reverse:
        a, b = -b, -a
    a[::7, -1] = 0.25
    b[::7, -1] = 0.0
    inverse_cap = np.full(len(a), 0.1)
    if intermediate_caps:
        # Start a fresh acceleration and braking ramp at each local speed limit.
        inverse_cap[107::173] = 8.0
    projected = _projection_caps(a, b, inverse_cap)
    args = a, b, inverse_cap, projected, 0.125, end_x
    np.testing.assert_array_equal(
        ToppraTrajectory._solve_intervals(*args), solve_intervals(*args)
    )


def test_an_infinite_cap_match_does_not_make_the_node_feasible():
    a = -np.ones((6, 1))
    a[[1, 3]] = 0.0
    b = np.ones_like(a)
    inverse_cap = np.zeros(len(a))
    projected = _projection_caps(a, b, inverse_cap)
    with pytest.raises(ValueError, match="infeasible near gridpoint 3"):
        ToppraTrajectory._solve_intervals(a, b, inverse_cap, projected, 0.0, 0.0)


@pytest.mark.parametrize("end_x", [0.0, 0.125])
@pytest.mark.parametrize("pattern", ["mixed", "uncapped", "tight", "alternating"])
def test_batched_transitions_match_sequential_bounds_across_chunks(pattern, end_x):
    # Span several batches. Each strip limits the squared speed change.
    count, width = 529, 33
    generator = np.random.default_rng(3803)
    coefficients = generator.uniform(0.1, 1.0, (count, width))
    inverse_cap = np.ones(count)
    if pattern == "uncapped":
        # Local caps are infinite, while successive reachable bounds are finite.
        inverse_cap.fill(0.0)
    if pattern == "alternating":
        # Incoming and outgoing velocity limits exchange roles. The
        # accelerating stretches fall below the predicted caps.
        inverse_cap[:] = np.resize([2.0, 0.25, 0.125, 0.5], count)
        coefficients.fill(1.0)
    if pattern == "tight":
        # Nearly every step needs to be recomputed with its actual neighbor.
        coefficients *= 1024.0
    left, right = coefficients, -coefficients
    if pattern == "mixed":
        # Include rows with no coupled terms, no positive b and varying
        # active masks, even at the beginning and end of the input.
        right[::3, ::2] = 0.0
        right[::4] = 0.0
        inverse_cap[::4] = 0.0
        right[1::5] = left[1::5]
    a = np.where(right < 0.0, -left, left)
    b = np.abs(right)
    projected = _projection_caps(a, b, inverse_cap)
    start_x = 0.0
    expected = solve_intervals(a, b, inverse_cap, projected, start_x, end_x)
    actual = ToppraTrajectory._solve_intervals(
        a, b, inverse_cap, projected, start_x, end_x
    )
    np.testing.assert_array_equal(actual, expected)
