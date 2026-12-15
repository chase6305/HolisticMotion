"""Screening preserves the complete symmetric-strip projection, including ties."""

import numpy as np
import pytest
from holistic_motion.trajectory import ToppraTrajectory, toppra


def _complete_caps(aa, bb, inverse_cap):
    """Evaluate every distinct strip pair without screening or row chunks."""

    count = aa.shape[1]
    left, right = np.triu_indices(count, k=1)
    determinant = np.abs(aa[:, left] * bb[:, right] - bb[:, left] * aa[:, right])
    valid = (bb[:, left] != 0.0) & (bb[:, right] != 0.0) & (determinant > 0.0)
    pair = np.divide(
        np.abs(bb[:, left]) + np.abs(bb[:, right]),
        determinant,
        out=np.full_like(determinant, np.inf),
        where=valid,
    )
    velocity = inverse_cap[:, None]
    divisor = np.abs(aa) * velocity
    valid = (((aa < 0.0) & (bb > 0.0)) | ((aa > 0.0) & (bb < 0.0))) & (divisor > 0.0)
    bound = np.divide(
        np.abs(bb) + velocity,
        divisor,
        out=np.full_like(divisor, np.inf),
        where=valid,
    )
    return np.minimum(
        np.min(pair, axis=1, initial=np.inf),
        np.min(bound, axis=1, initial=np.inf),
    ).astype(float)


@pytest.mark.parametrize("count", [47, 48, 96, 384])
@pytest.mark.parametrize("pattern", range(13))
@pytest.mark.parametrize("strided", [False, True])
def test_screening_preserves_every_pair_minimum(count, pattern, strided):
    generator = np.random.default_rng(72193 + pattern)
    aa = generator.normal(size=(7, count))
    bb = generator.normal(size=aa.shape)
    if pattern == 1:
        aa *= 10.0 ** generator.uniform(-90.0, 90.0, aa.shape)
        bb *= 10.0 ** generator.uniform(-90.0, 90.0, bb.shape)
    elif pattern == 2:
        aa *= 1e-101  # The original product range is valid, outside screening.
        bb *= 1e-101
    elif pattern == 3:
        aa *= 1e101
        bb *= 1e101
    elif pattern == 4:
        aa = bb * generator.normal(size=(7, 1))
    elif pattern == 5:
        aa = bb * generator.normal(size=(7, 1)) + 1e-14 * aa
    elif pattern == 6:
        aa[:, 1:] = aa[:, :1]
        bb[:, 1:] = bb[:, :1]
    elif pattern == 7:
        aa[:, ::3] = 0.0
        bb[:, ::2] = -0.0
    elif pattern == 8:
        aa[0] *= 1e-101
        bb[1] *= 1e101
        aa[2] = 0.0
        bb[3] = 0.0
    elif pattern == 9:
        aa = np.round(aa, 1)
        bb = np.round(bb, 1)
    elif pattern == 10:
        aa[:, :] = 1.0 - 128.0 * np.finfo(float).eps
        aa[:, ::2] *= -1.0
        aa[:, :2] = [1.0, -1.0]
        bb[:, :] = 1.0
    elif pattern == 11:
        # A large center makes the residual error bound deliberately coarse.
        bb = generator.uniform(0.1, 2.0, bb.shape)
        aa = -1e12 * bb + aa
    elif pattern == 12:
        aa = -bb
    inverse_cap = generator.uniform(0.1, 2.0, 7)
    if strided:
        storage_a = np.empty((aa.shape[0], 2 * aa.shape[1]))
        storage_b = np.empty_like(storage_a)
        storage_a[:, ::2], storage_b[:, ::2] = aa, bb
        aa, bb = storage_a[::-2, ::2], storage_b[::-2, ::2]
        inverse_cap = inverse_cap[::-2]
        assert not aa.flags.c_contiguous
        assert aa.strides[0] < 0 and aa.strides[1] > aa.itemsize
    before = (aa.tobytes(), bb.tobytes(), inverse_cap.tobytes())
    expected = _complete_caps(aa, bb, inverse_cap)
    actual = toppra._projection_caps(aa, bb, inverse_cap)
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()
    assert (aa.tobytes(), bb.tobytes(), inverse_cap.tobytes()) == before


@pytest.mark.parametrize("count", [6, 9, 15])
def test_screening_long_narrow_problems_preserves_the_complete_projection(count):
    generator = np.random.default_rng(3919)
    aa, bb = generator.normal(size=(2, 1101, count))
    aa[::2] = -bb[::2]
    inverse_cap = generator.uniform(0.1, 2.0, len(aa))
    expected = _complete_caps(aa, bb, inverse_cap)
    actual = toppra._projection_caps(aa, bb, inverse_cap)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("scale", [1e-10, 1.0, 1e10])
def test_other_coefficient_dtypes_keep_complete_projection(dtype, scale):
    generator = np.random.default_rng(719)
    aa = (scale * generator.normal(size=(5, 48))).astype(dtype)
    bb = (scale * generator.normal(size=aa.shape)).astype(dtype)
    aa[:, ::3], bb[:, ::4] = 0.0, -0.0
    inverse_cap = np.full(5, scale, dtype=dtype)
    assert (
        toppra._projection_caps(aa, bb, inverse_cap).tobytes()
        == _complete_caps(aa, bb, inverse_cap).tobytes()
    )


@pytest.mark.parametrize("count", [127, 128, 129, 257, 259])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.longdouble])
def test_complete_projection_keeps_minima_across_strip_blocks(count, dtype):
    # A winner within the final block, across two blocks, or contributed
    # by the velocity cap alone. The last row has no finite bound.
    aa = np.zeros((4, count), dtype=dtype)
    bb = np.zeros_like(aa)
    aa[0, -2:], bb[0, -2:] = [0.5, -0.5], 1.0
    aa[1, [0, -1]], bb[1, [0, -1]] = [0.25, -0.25], -1.0
    aa[2, -1], bb[2, -1] = -2.0, 0.5
    inverse_cap = np.ones(4, dtype=dtype)
    expected = _complete_caps(aa, bb, inverse_cap)
    with np.errstate(all="raise"):
        pairs = toppra._pair_projection_caps(aa, bb)
        actual = toppra._projection_caps(aa, bb, inverse_cap)
    without_velocity = _complete_caps(aa, bb, np.zeros_like(inverse_cap))
    assert pairs.astype(float).tobytes() == without_velocity.tobytes()
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("count", [15, 16, 17, 47, 48])
def test_near_ties_are_retained_on_both_sides_of_screening(count):
    # The velocity cap can lose by a single ulp. In the other row two
    # nearly identical lower endpoints compete for the same upper one.
    # Repeat the rows to exercise screening even on narrower matrices.
    columns = np.arange(count)
    bb = np.stack(
        [np.array([0.9, 0.5])[columns % 2], np.array([0.1, 0.7, 0.4])[columns % 3]]
    )
    aa = np.stack(
        [
            np.array([-0.8, -0.6])[columns % 2],
            -2.0 * bb[1] + np.array([0.1, -0.1, 0.1])[columns % 3],
        ]
    )
    aa, bb = np.tile(aa, (72, 1)), np.tile(bb, (72, 1))
    inverse_cap = np.tile([0.1, 0.0], 72)
    with np.errstate(all="raise"):
        expected = _complete_caps(aa, bb, inverse_cap)
        actual = toppra._projection_caps(aa, bb, inverse_cap)
    assert expected[0] < 10.0
    assert actual.tobytes() == expected.tobytes()


def test_velocity_winner_needs_no_pair_table(monkeypatch):
    # At x=y the strip residuals are small. The velocity projection
    # therefore wins over all pairs even though the strips are distinct.
    bb = np.linspace(0.1, 2.0, 1536)[None, :]
    aa = 0.01 - bb
    inverse_cap = np.array([1.0])
    expected = np.min((bb + 1.0) / -aa)

    def unexpected(*args, **kwargs):
        pytest.fail("a certified velocity winner needs no pair indices")

    monkeypatch.setattr(np, "triu_indices", unexpected)
    with np.errstate(all="raise"):
        actual = toppra._projection_caps(aa, bb, inverse_cap)
    assert actual[0] == expected


def test_velocity_only_projection_has_no_coupled_bound():
    # Independent velocity caps can restrict each node but create no pair.
    aa = np.empty((3, 0))
    bb, inverse_cap = aa.copy(), np.ones(3)
    np.testing.assert_array_equal(
        toppra._projection_caps(aa, bb, inverse_cap), np.full(3, np.inf)
    )


def test_wide_projection_bounds_complete_pair_storage(monkeypatch):
    # Outside the screening range every pair must be visited. Guard the
    # index request before NumPy can allocate a full quadratic table.
    count = 1536
    aa = np.zeros((1, count))
    bb = np.zeros_like(aa)
    aa[0, [0, -1]], bb[0, [0, -1]] = [1e101, -1e101], 1e101
    inverse_cap = np.ones(1)
    original = np.triu_indices

    def bounded(n, k=0, m=None):
        assert n * (n if m is None else m) <= 1 << 14
        return original(n, k=k, m=m)

    monkeypatch.setattr(np, "triu_indices", bounded)
    with np.errstate(all="raise"):
        cap = toppra._projection_caps(aa, bb, inverse_cap)
    assert cap[0] == (2e101 / (2.0 * (1e101 * 1e101)))


def test_cross_block_products_keep_the_diagonal_rounding_dtype():
    # The two products round to the same float32 value. Comparing the pair
    # across a block boundary must not turn an infinite cap into a finite one.
    aa = np.zeros((1, 129))
    bb = np.zeros_like(aa)
    aa[0, [0, -1]] = 1.0
    bb[0, [0, -1]] = [1.0, 1.0 + 2.0**-25]
    inverse_cap = np.zeros(1)
    assert np.isinf(toppra._projection_caps(aa.astype(np.float32), bb, inverse_cap)[0])


def test_complete_projection_does_not_evaluate_self_pairs():
    # Squaring the isolated large normal overflows. No distinct pair does.
    aa = np.ones((1, 259))
    aa[0, 128] = 1e200
    bb, inverse_cap = aa.copy(), np.ones(1)
    with np.errstate(all="raise"):
        assert np.isinf(toppra._projection_caps(aa, bb, inverse_cap)[0])


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["strip", "velocity"])
def test_large_projection_rejects_nonfinite_coefficients(invalid, field):
    aa, bb, inverse_cap = np.ones((2, 48)), np.ones((2, 48)), np.ones(2)
    if field == "strip":
        bb[1, -3] = invalid
    else:
        inverse_cap[1] = invalid
    with pytest.raises(ValueError, match="constraints must be finite"):
        toppra._projection_caps(aa, bb, inverse_cap)


@pytest.mark.parametrize("count", [47, 48, 384])
def test_projection_accepts_empty_row_batches(count):
    aa = np.empty((0, count))
    assert toppra._projection_caps(aa, aa.copy(), np.empty(0)).shape == (0,)


@pytest.mark.parametrize("scale", [1e-200, 1e-101, 1.0, 1e101, 1e155])
@pytest.mark.parametrize("zero_columns", [False, True])
def test_exact_difference_strips_preserve_underflow_and_overflow(scale, zero_columns):
    generator = np.random.default_rng(7231)
    bb = scale * generator.uniform(-1.0, 1.0, (3, 48))
    if zero_columns:
        bb[:, ::3] = -0.0
    aa, inverse_cap = -bb, np.ones(3)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        expected = _complete_caps(aa, bb, inverse_cap)
        actual = toppra._projection_caps(aa, bb, inverse_cap)
    assert actual.tobytes() == expected.tobytes()


def test_negligible_pilot_products_preserve_caller_floating_error_policy():
    aa = np.zeros((1, 48))
    bb = np.full_like(aa, 1e100)
    aa[0, 1], bb[0, 0] = 1e-100, 1e-100
    inverse_cap = np.ones(1)
    with np.errstate(all="raise"):
        expected = _complete_caps(aa, bb, inverse_cap)
        actual = toppra._projection_caps(aa, bb, inverse_cap)
        assert actual.tobytes() == expected.tobytes()
        assert all(policy == "raise" for policy in np.geterr().values())


def test_complete_fallback_preserves_underflow_exceptions():
    generator = np.random.default_rng(719)
    aa = 1e-200 * generator.normal(size=(1, 48))
    bb = 1e-200 * generator.normal(size=aa.shape)
    inverse_cap = np.ones(1)
    with np.errstate(under="raise"), pytest.raises(FloatingPointError):
        toppra._projection_caps(aa, bb, inverse_cap)


@pytest.mark.parametrize("unique_count", [1, 2, 3, 8, 9, 17])
@pytest.mark.parametrize("perturb", [False, True])
def test_exact_candidate_duplicates_preserve_distinct_and_nearby_normals(
    unique_count, perturb
):
    generator = np.random.default_rng(19121)
    template = np.arange(96) % unique_count
    aa = np.where(template % 2, -1.0, 1.0)
    bb = (template + 1).astype(float)
    permutation = generator.permutation(96)
    signs = generator.choice([-1.0, 1.0], size=96)
    aa, bb = (aa[permutation] * signs)[None, :], (bb[permutation] * signs)[None, :]
    if perturb:
        aa[0, 0] = np.nextafter(aa[0, 0], np.inf)
    inverse_cap = np.ones(1)
    with np.errstate(all="raise"):
        expected = _complete_caps(aa, bb, inverse_cap)
        actual = toppra._projection_caps(aa, bb, inverse_cap)
    assert actual.tobytes() == expected.tobytes()


def test_ambiguous_rows_can_have_different_numbers_of_distinct_strips(monkeypatch):
    # At x=1 the positive and negative strips meet at -y/x=0. All
    # constraints tie, but each row has only a few distinct normals.
    index = np.arange(96)[None, :] % np.array([[2], [8], [24]])
    aa = np.where(index % 2, 1.0, -1.0)
    bb = index + 0.5
    inverse_cap = np.zeros(3)
    expected = _complete_caps(aa, bb, inverse_cap)
    original = np.triu_indices

    def bounded(n, k=0, m=None):
        assert n <= 24
        return original(n, k=k, m=m)

    monkeypatch.setattr(np, "triu_indices", bounded)
    with np.errstate(all="raise"):
        actual = toppra._projection_caps(aa, bb, inverse_cap)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dof,active", [(16, 16), (32, 16), (64, 64)])
@pytest.mark.parametrize("coordinate,clock", [(1.0, 1.0), (1e200, 1e-80), (1e-6, 1e6)])
@pytest.mark.parametrize("grid_kind", ["uniform", "clustered", "default"])
@pytest.mark.parametrize("end_speed", [0.0, 1e-6])
def test_screened_trajectories_preserve_profiles_and_motion(
    monkeypatch, dof, active, coordinate, clock, grid_kind, end_speed
):
    generator = np.random.default_rng(19371)
    points = generator.normal(size=(12, dof))
    if active < dof:
        points[:, active:] = points[0, active:]
    velocity = generator.uniform(0.8, 1.5, dof)
    acceleration = generator.uniform(2.0, 4.0, dof)
    options = {
        "start_path_velocity": 1e-6 * clock,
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
    with monkeypatch.context() as context:
        context.setattr(toppra, "_projection_caps", _complete_caps)
        reference = ToppraTrajectory(*arguments, **options)
    for name in ("gridpoints", "path_speeds", "path_accelerations", "times"):
        assert (
            getattr(actual.result, name).tobytes()
            == getattr(reference.result, name).tobytes()
        )
    times = np.r_[
        actual.result.times, actual.duration * generator.uniform(0.0, 1.0, 37)
    ]
    for value, expected in zip(actual.sample(times), reference.sample(times)):
        assert value.tobytes() == expected.tobytes()
