"""Sampling returns independent buffers and leaves spline/timing data intact."""

import numpy as np
import pytest
from holistic_motion.trajectory import ToppraTrajectory


@pytest.mark.parametrize(
    "coordinate,clock",
    [
        (1.0, 1e-80),
        (1.0, 1.0),
        (1.0, 1e80),
        (1e200, 1e-80),
        (1e200, 1.0),
        (1e307, 1e-120),
    ],
)
@pytest.mark.parametrize("dof", [1, 7, 32])
@pytest.mark.parametrize("queries", ["empty", "single", "strided"])
def test_sampling_buffers_do_not_alias_model_or_previous_results(
    coordinate, clock, dof, queries
):
    parameter = np.linspace(0.0, 1.0, 5)[:, None]
    points = 0.4 * parameter + 0.001 * np.sin(4 * parameter + np.arange(dof))
    if dof > 1:
        points[:, -1] = 0.2
    trajectory = ToppraTrajectory(
        points * coordinate,
        np.full(dof, 0.8 * coordinate * clock),
        np.full(dof, ((2.0 * coordinate) * clock) * clock),
        grid_size=65,
        start_path_velocity=0.001 * clock,
        end_path_velocity=0.002 * clock,
    )
    model = trajectory._path_model
    coefficients = [model.a, model.b, model.c, model.d]
    if model._normalized_coefficients is not None:
        coefficients.extend(model._normalized_coefficients)
    original_coefficients = [array.copy() for array in coefficients]
    fields = ("gridpoints", "path_speeds", "path_accelerations", "times")
    original_result = {name: getattr(trajectory.result, name).copy() for name in fields}
    if queries == "empty":
        times = np.empty(0)
    elif queries == "single":
        times = np.array([0.371 * trajectory.duration])
    else:
        times = (np.linspace(-0.1, 1.1, 102) * trajectory.duration)[::-3]
        assert not times.flags.c_contiguous
    original_times = times.copy()
    initial = trajectory.sample(times)
    snapshots = [value.copy() for value in initial]
    subsequent = trajectory.sample(times)
    for old, new, snapshot in zip(initial, subsequent, snapshots):
        assert old.shape == (times.size, dof)
        np.testing.assert_array_equal(old, snapshot)
        np.testing.assert_array_equal(new, snapshot)
        assert not np.shares_memory(old, new)
        new[:] = 0.0
        np.testing.assert_array_equal(old, snapshot)
    repeated = trajectory.sample(times)
    for value, snapshot in zip(repeated, snapshots):
        np.testing.assert_array_equal(value, snapshot)
    np.testing.assert_array_equal(times, original_times)
    for value, original in zip(coefficients, original_coefficients):
        np.testing.assert_array_equal(value, original)
    for name, original in original_result.items():
        np.testing.assert_array_equal(getattr(trajectory.result, name), original)


@pytest.mark.parametrize("count", [2, 5])
@pytest.mark.parametrize(
    "dof,coordinate,clock", [(1, 1.0, 1.0), (7, 1e200, 1e-80), (4, 1e307, 1e-307)]
)
def test_large_queries_match_small_batches_and_bound_spline_scratch(
    monkeypatch, count, dof, coordinate, clock
):
    generator = np.random.default_rng(8452)
    points = generator.uniform(-0.3, 0.3, (count, dof))
    velocity = np.full(dof, coordinate * clock)
    acceleration = 2.0 * velocity * clock
    if coordinate == 1e307:
        # A stationary coordinate makes the acceleration unit factor too
        # small to cache. Exercise exponent restoration into an output slice.
        points.fill(0.0)
        points[:, 0] = np.linspace(0.0, 1.0, count)
        acceleration.fill(1.0)
    trajectory = ToppraTrajectory(
        points * coordinate, velocity, acceleration, grid_size=65
    )
    reference_times = np.r_[
        trajectory.result.times,
        generator.uniform(-0.1, 1.1, 128) * trajectory.duration,
    ]
    expected = trajectory.sample(reference_times)
    # Include repeated, unsorted and out-of-domain times in a read-only view.
    # For a single joint the last block contains one scalar.
    indices = generator.integers(reference_times.size, size=65538)
    indices[1] = len(trajectory.result.times) // 2
    query = reference_times[indices][::-2]
    query.setflags(write=False)
    sizes = []
    evaluate = trajectory._path_model._evaluate

    def observe(values, **kwargs):
        sizes.append(values.size * dof)
        return evaluate(values, **kwargs)

    monkeypatch.setattr(trajectory._path_model, "_evaluate", observe)
    actual = trajectory.sample(query)
    if count == 2:
        assert not sizes
    else:
        assert len(sizes) > 1 and max(sizes) <= 1 << 16
    for value, reference in zip(actual, expected):
        assert value.flags.writeable
        assert value.tobytes() == reference[indices[::-2]].tobytes()
    for index, value in enumerate(actual):
        assert not any(np.shares_memory(value, other) for other in actual[:index])


@pytest.mark.parametrize("count,dof", [(2, 2), (5, 2), (5, 8)])
@pytest.mark.parametrize("coordinate,clock", [(1.0, 1.0), (1.0, 1e-80), (1e200, 1e-80)])
def test_single_samples_match_batched_clipping_and_interval_selection(
    count, dof, coordinate, clock
):
    s = np.linspace(0.0, 1.0, count)
    points = np.full((count, dof), -0.0)
    points[:, 0], points[:, -1] = s, 0.15 * np.sin(4.0 * s)
    trajectory = ToppraTrajectory(
        points * coordinate,
        np.full(dof, coordinate * clock),
        np.full(dof, (2.0 * coordinate * clock) * clock),
        grid_size=65,
        start_path_velocity=-0.0,
        end_path_velocity=1e-18 * clock,
    )
    # Include both sides of a timing node and the exact final waypoint.
    node, end = trajectory.result.times[[21, -1]]
    times = np.array(
        [
            -end,
            -0.0,
            0.0,
            np.nextafter(node, 0.0),
            node,
            np.nextafter(node, end),
            0.53 * end,
            np.nextafter(end, 0.0),
            end,
            2.0 * end,
        ]
    )
    expected = trajectory.sample(times)
    for i, time in enumerate(times):
        for single, batch in zip(trajectory.sample([time]), expected):
            assert single.shape == (1, dof)
            assert single.tobytes() == batch[i].tobytes()


@pytest.mark.parametrize("dof,scale", [(3, 1.0), (3, 1e200), (16, 1e200)])
def test_clustered_end_samples_match_across_row_layouts(dof, scale):
    points = np.full((4, dof), -0.0)
    points[:, 0] = [0.0, 0.2, 0.6, 1.0]
    points[:, -1] = [1.0, 0.3, 0.5, 0.0]
    cluster = 1.0 - np.array([90, 30, 10, 5, 3, 1, 0]) * 2.0**-39
    trajectory = ToppraTrajectory(
        points * scale,
        np.full(dof, scale),
        np.full(dof, 2.0 * scale),
        gridpoints=np.r_[0.0, 0.2, 0.75, cluster],
        start_path_velocity=0.125,
        end_path_velocity=0.25,
    )
    # Cross a timing node and the switch to integrating from the endpoint.
    node, last, end = trajectory.result.times[[-4, -2, -1]]
    middle = last + 0.5 * (end - last)
    times = np.array(
        [
            np.nextafter(node, 0.0),
            node,
            np.nextafter(node, end),
            np.nextafter(middle, last),
            middle,
            np.nextafter(middle, end),
            np.nextafter(end, 0.0),
        ]
    )
    separate = [trajectory.sample(time) for time in times]
    consecutive = trajectory.sample(np.r_[0.0, times, end])
    # Interleaving terminal and earlier samples forces noncontiguous writes.
    edges = np.resize([-1, 0], times.size)
    interleaved = np.column_stack((times, trajectory.result.times[edges]))
    scattered = trajectory.sample(interleaved.ravel())
    for order, batch in enumerate(consecutive):
        expected = np.concatenate([values[order] for values in separate])
        assert batch[1:-1].tobytes() == expected.tobytes()
        assert scattered[order][::2].tobytes() == expected.tobytes()
        assert scattered[order][1::2].tobytes() == batch[edges].tobytes()


@pytest.mark.parametrize(
    "count,dof,scale", [(2, 3, 1.0), (5, 3, 1.0), (5, 3, 1e200), (5, 16, 1e200)]
)
def test_terminal_block_matches_mixed_queries_across_output_slices(count, dof, scale):
    points = np.full((count, dof), -0.0)
    s = np.linspace(0.0, 1.0, count)
    points[:, 0], points[:, -1] = s, 0.2 * np.sin(5 * s)
    trajectory = ToppraTrajectory(
        points * scale,
        np.full(dof, scale),
        np.full(dof, 2 * scale),
        end_path_velocity=0.01,
    )
    last, end = trajectory.result.times[-2:]
    near = np.array([end - (end - last) * 1e-7, np.nextafter(end, 0.0), end])
    # Interleave earlier times to evaluate the final cubic in a mixed block.
    mixed = trajectory.sample(np.column_stack((near, np.zeros(3))).ravel())
    expected = [value[::2] for value in mixed]
    # Cross a block boundary and leave a short final slice.
    indices = np.arange((1 << 16) // (dof + 3) + 3) % len(near)
    batch = trajectory.sample(near[indices])
    for result, reference in zip(batch, expected):
        assert result.shape == (indices.size, dof)
        assert result.tobytes() == reference[indices].tobytes()
    for index, time in enumerate(near[:2]):
        single = trajectory.sample([time])
        one_near = trajectory.sample([0.0, time, end])
        for scalar, row, reference in zip(single, one_near, expected):
            assert scalar.tobytes() == row[1].tobytes() == reference[index].tobytes()
