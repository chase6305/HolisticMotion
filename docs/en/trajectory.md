# Trajectory timing

<div class="language-switcher">English · <a href="../zh_CN/trajectory.html">简体中文</a></div>

HolisticMotion provides geometric path generation and time parametrization as
separate operations. `ToppraTrajectory` retimes an existing joint waypoint
path while preserving its geometry.

```python
from holistic_motion.trajectory import ToppraTrajectory

trajectory = ToppraTrajectory(
    [[0.0, 0.0], [0.4, -0.2], [1.0, 0.5]],
    max_velocity=[1.0, 0.8],
    max_acceleration=[2.0, 1.5],
)
times, position, velocity, acceleration = trajectory.sample_uniform(200)
```

Waypoint, limit, and timing-result arrays are immutable owned snapshots.
`sample()` and `sample_uniform()` return new arrays that applications may
modify freely without changing the trajectory object.
Both timing backends require real inputs; complex arrays and scalar parameters
raise `TypeError`, including complex values with zero imaginary components.
NumPy validation also checks nested object arrays and rejects cyclic objects
before conversion; shared acyclic real objects remain supported.

NumPy uses scaled chord norms when squaring finite coordinates would overflow.
Unrepresentable waypoint differences or chord lengths raise `ValueError`.

## TOPPRA timing with NumPy

TOPPRA uses squared path speed as its state. For more than two waypoints it
propagates controllable intervals backward and selects the largest reachable
speed at each forward step. It needs no external LP/QP solver or upstream
TOPPRA package.

A two-waypoint natural spline is a straight line. Its derivative is constant,
so every acceleration constraint bounds the change in squared path speed.
NumPy retains the tightest bound for each interval. It compares nearly tied
joints at the interval's actual width to preserve floating-point rounding.
The velocity cap and cumulative acceleration budgets from both ends determine
the squared-speed profile. NumPy checks whether the requested speed change
is feasible using `(end - start) * (end + start)` before rounding can erase
the difference between the squared speeds. When subtracting two profile
values would lose precision, it computes the interval acceleration from
the distances covered during acceleration and braking. A two-node grid
with both endpoints at rest needs refinement.

### Physical units and numerical range

For extreme spatial and time scales, the solver and sampler normalize speed
and then restore physical units. Small positive speeds remain valid when
representable. Both backends keep inactive joint constraints finite when a
normalized limit underflows, including their Torch adjoints.
In NumPy, a joint that moves by a subnormal amount can still constrain the
path. The solver scales that coordinate and its limits by the same power of
two after computing the physical chord lengths. The trajectory's public
arrays and samples use the original units.
For very large NumPy geometry, the spline solve scales coordinate differences
per axis and acceleration constraints normalize before short-interval division.
Large-coordinate sampling combines motion in normalized spline coordinates,
then restores coordinate and time units together using cached representable
factors or their binary exponents.
This avoids intermediate overflow and underflow while retaining representable
physical outputs. Constraint ratios also retain their limits when a normalized
limit alone would overflow. Construction raises `ValueError` if physical spline
coefficients, constraint-grid positions or derivatives are nonfinite.
If unscaled interval coefficients exceed float64 range, a binary speed unit is
chosen from conservative logarithmic bounds before forming those coefficients.
This also supports very large paths with ordinary physical limits on fine grids.
NumPy treats a bound beyond the representable squared-speed range as
nonbinding. Other joints still constrain the trajectory. The returned speeds,
their squares and all times must be finite. If restoring physical units
overflows at the largest float64 value, NumPy checks the derivative at half
scale. It returns the signed limit only within the relative rounding tolerance
(`1e-10` for velocity and `1e-8` for acceleration). Larger overflows raise
`ValueError`.

### Boundary speeds and sampling

A zero terminal speed puts rest in every backward controllable interval.
NumPy then needs only the upper bound, following the approach in EmbodiChain's
`feat/differentiable-toppra` branch (commits `49d76866` and `748006a1`).
For a nonzero terminal speed it propagates both bounds until an interval
includes rest. Setting both adjacent squared speeds to zero satisfies every
earlier interval, so the remaining lower bounds are also zero. Both cases
support a nonzero initial speed. A moving terminal boundary retains both
forward feasibility checks along the whole path.
The default API retains its NumPy-only runtime and natural cubic geometry.
The optional Torch API below adds differentiable CPU/CUDA execution.

`start_path_velocity` and `end_path_velocity` specify speeds of the normalized
chord-length parameter. Both default to zero. NumPy preserves feasible
requests without rescaling the final timing. If a positive speed rounds to
zero when squared in solver units, construction raises `ValueError`.
For very slow intervals, NumPy uses a local time unit to avoid squaring
an elapsed time that would overflow. A path acceleration can round to zero
in the result array while its contribution to a joint acceleration remains
representable. Sampling retains this contribution.

At an interior timing node, NumPy sampling uses the acceleration of the
interval to its right. At and beyond the final time it uses the exact last
waypoint, the terminal path speed and the last interval's acceleration.
At both endpoints it multiplies the physical path derivative by the
requested path speed to obtain joint velocity.
Just before the end, NumPy integrates backward from the terminal speed
and evaluates the final polynomial relative to the last waypoint. This
preserves a small remaining displacement even when the normalized path
parameter would round to one.

## Differentiable CPU and CUDA timing

Install the `differentiable` extra (`pip install 'holistic-motion[differentiable]'`).
CUDA execution additionally needs a CUDA-enabled PyTorch installation compatible
with your GPU and driver. This Python backend is independent of the native
library's CMake CUDA option and requires no Warp or native extension.
When using it without the compiled extension, set
`HOLISTICMOTION_PURE_PYTHON=1` in the environment before importing the package.

```python
import torch
from holistic_motion.trajectory import retime_path_torch

points = torch.tensor(
    [[0.0, 0.0], [0.4, -0.2], [1.0, 0.5]],
    dtype=torch.float64, device="cuda", requires_grad=True,
)
velocity = torch.tensor([1.0, 0.8], device="cuda", requires_grad=True)
trajectory = retime_path_torch(points, velocity, [2.0, 1.5], grid_size=61)
times, q, dq, ddq = trajectory.sample_uniform(100)
loss = trajectory.duration + 0.01 * q.square().mean()
loss.backward()  # points.grad and velocity.grad stay on CUDA
```

Use `device="cpu"` for CPU execution. `TorchToppraTrajectory` is the matching
class; the existing `retime_path` and `ToppraTrajectory` remain NumPy APIs.
Importing the NumPy API does not import Torch.

For paths with at least 16 waypoints, the Torch natural-cubic spline can use
parallel cyclic reduction of its symmetric tridiagonal system. Elimination
takes logarithmically many tensor stages and linear scratch storage. Its backward
solves the same system for its adjoint, saving only the matrix diagonals and
solution. One residual-correction solve improves relative accuracy in small
solution components; spline tests check the original equations in extended
precision and second derivatives against a dense solve.
CUDA uses this parallel solve for long paths. On CPU, wide or large inputs
retain the sequential solve to avoid extra memory traffic. The CPU threshold
also accounts for whether the spline needs gradients: backward can amortize
larger parallel working sets than forward alone. Shorter paths also use the
sequential solve. The reachability passes still
run sequentially along the timing grid. To measure the spline separately from
complete construction, sampling, and backward, run
`python benchmarks/torch_spline_benchmark.py --baseline /path/to/baseline.py --device cuda --output /tmp/spline.json`.
Use `--device cpu` for CPU timings. The benchmark alternates the two modules
and checks their values and first derivatives before timing.


For CPU paths with at least 16 degrees of freedom, projection first screens
acceleration-strip pairs using a conservative residual bound. At most eight
retained distinct oriented strips are compared with every original strip; exact
duplicates retain their lowest original index. Candidate scratch follows the
largest retained set in the current batch, without padding every batch to eight
strips. Exact equal or opposite coefficient
relations with zero pair determinants need only the velocity candidates. Uncertain
coefficient ranges or larger retained sets use complete pair enumeration. Nearly
proportional strips skip the pilot search, and distinct absolute b coefficients
avoid unnecessary duplicate sorting. These cost decisions keep every original
constraint. The selected bound
and its original first-pair tie order are preserved, including their first and
second derivatives on the selected branch. Screening uses Torch float64 tensors
on CPU and adds no NumPy dependency or global Torch settings. CUDA and smaller
CPU problems retain complete enumeration. To measure the complete high-DOF
workload, add `--scopes trajectory --dofs 16 32 64` to the benchmark above.

At 128 or more degrees of freedom on CPU, float64 projection avoids reserving
the complete quadratic pair-index table before screening. Selected pair ranks
are decoded using integer row boundaries, preserving the original first tie.
If full enumeration is needed, consecutive blocks target at most 262,144
pairs and 2 MiB per float64 candidate buffer. A single exceptionally
wide row can exceed those targets; input storage and other linear workspaces are
additional. Enumeration still does quadratic arithmetic, but its pair-index and
candidate scratch no longer grow quadratically with the number of strips.
CUDA, non-float64 internal projections, and smaller CPU problems keep their
existing dispatch. Waypoints of lower precision still use float64 internally.

Inputs may be `(N, D)` or batched `(B, N, D)`. Positive symmetric velocity and
acceleration limits may be scalars, `(D,)`, or `(B, D)` tensors; boundary path
speeds may be scalars or `(B,)`. All numerical work runs on the waypoint device,
including the spline, constraints, reachability solve, and sampling. Validation
and terminal-speed dispatch synchronize with the host; this is not a CUDA-graph-capturable API.
Invalid or infeasible rows reject the entire batch with `ValueError`.
Limits, boundary speeds, and sample times must be real; complex tensors and
arrays are rejected before conversion.

Timing fields in `TorchToppraResult`, duration, and returned sample times use
float64. Positions and derivatives use the waypoint dtype (float16, bfloat16,
float32, or float64). Sampling raises if outputs cannot be represented in that
dtype. A single path returns `(T, D)` motion; a batch returns `(B, T, D)`.
`sample(times)` accepts shared `(T,)` or per-path `(B, T)` times, clamps each to
its path duration, and differentiates through those times. Result tensors are
copies separate from internal sampling state; ordinary Torch rules against
mutating tensors needed by backward still apply.

Autograd covers waypoints, limits, boundary speeds, and sample times. These are
piecewise derivatives with active constraints, segment lookups, and grid
topology fixed; they are not guaranteed at switches. The square-root adjoint
at zero path speed is defined as zero. Tests validate first-order derivatives;
this is not a smooth relaxation of TOPPRA.
Changing spline elimination order changes float64 rounding. Ill-conditioned
timing branches can amplify these small forward differences in end-to-end
gradients; the implicit spline Jacobian is checked separately at fixed forward
values, as well as against independent first- and second-derivative references.
Extremely short parameter intervals can also amplify rounding in squared speeds
into visible differences in the reported path-parameter accelerations; those
values alone do not measure physical joint acceleration.
For conditioned timing profiles, Torch also checks physical velocity and
acceleration using binary unit scaling, uncancelled polynomial terms, and the
stored interval clocks. A nonfinite bound or a bound above `1 + 1e-8` times
the corresponding limit raises `ValueError` for the entire batch. Very short
intervals and large endpoint speeds can expose this loss of float64 resolution.
The bound is conservative: a physically safe profile may still be rejected
when it cannot be certified at the available precision. Certification applies
to the internal float64 profile; sampled outputs still round to the waypoint dtype.
Better separated waypoints or a coarser timing grid can reduce cancellation.
Projected stops retain zero speed and the same zero adjoint when the constraint
residual differs from zero only by floating-point roundoff. If a coarse grid
produces adjacent stops, construction raises an error asking for a finer grid.
When the next-speed coefficient has only a roundoff-sized effect throughout
the reachable interval, it does not force a stop. This applies to NumPy and
Torch timing, including batched CPU/CUDA gradients.

The solver normalizes each path's speed units before eliminating constraints,
so large changes of time units do not overflow intermediate squared speeds
or poison inactive-constraint gradients. Sampling keeps the path clock in those
normalized units to avoid squaring very large physical times. Physical outputs still need to be
representable in float64 and in the requested sample dtype. For paths with
more than two waypoints, a batch whose terminal speeds are all zero uses a
shorter controllability pass; mixed or nonzero terminal speeds retain both
lower and upper bounds. Both passes retain autograd and validate every forward
interval constraint. Inactive constraints retain zero denominator adjoints
even with subnormal limits or geometric derivatives, without forming an
overflowing reciprocal.

Two-waypoint paths have constant geometric derivatives. Their squared-speed
profile is the minimum of a constant velocity cap and cumulative acceleration
budgets from each endpoint. The tensor backend evaluates these prefix/suffix
budgets in batches, avoiding per-interval LP projection and reachability loops.
It retains the same grid, boundary feasibility checks, continuous interval
limits, and gradients to waypoints, limits, boundary speeds, and sample times.

Large coordinate units also use normalized chord-length knots and independently
scaled spline differences. Polynomial terms cancel before physical units are
restored, and acceleration ratios are formed before division by short intervals.
These scales are detached choices of units; gradients still propagate through
waypoints, limits, and interval widths. Both forward values and reverse-mode
intermediates are protected. Physical spline coefficients and sampled motion
must remain representable in float64.

The tensor backend places the same number of subdivisions in each spline
segment: `ceil((grid_size - 1) / (N - 1))`, with at least two for a two-waypoint
path. This keeps batch shapes fixed while differentiating chord-length knots.
Its default grid and duration can differ from NumPy's spacing-based grid. For
numerical comparisons, pass the tensor result's grid to NumPy as `gridpoints`.
Natural cubic geometry and continuous interval limits are the same. CUDA
support does not imply a speedup for small batches. With more than two
waypoints, reachability passes remain sequential along the grid and launch
Torch operations per interval.

In an audited Python 3.10 / Torch 2.13.0+cu130 environment, single-CPU-affinity
CUDA gradient stress runs completed 10,000 numerical comparisons but aborted
during interpreter shutdown. The native stack showed an autograd worker
reacquiring the GIL while destroying tensor Python references. Enclosing
evaluation and backward calls in `with torch.autograd.set_multithreading_enabled(False):`
avoided the abort in controlled runs. This thread-local context runs backward
on the calling thread. A related upstream [GIL shutdown race report](https://github.com/pytorch/pytorch/issues/179238)
describes the same finalization mechanism in another backend.

Run the batched forward/backward example without the compiled extension:

```bash
HOLISTICMOTION_PURE_PYTHON=1 PYTHONPATH=python \
  python examples/python/trajectory/toppra_differentiable.py --device cuda
```

Add `--optimize-steps 50` to optimize the example's interior waypoints with
Adam while keeping endpoints and motion limits fixed. Each interior coordinate
stays within 0.1 of its original value; the objective combines duration and a
small displacement penalty. The example reports its best iterate because
active constraints can switch during optimization. It also runs on CPU.

To compare revisions, extract the earlier tensor module and run
`benchmarks/compare_toppra_torch.py --baseline /path/to/earlier_toppra.py --device cuda`.
It checks values and gradients before alternating timed runs, and records
synchronized CUDA timings, peak allocations, and saved tensor storage as JSON.
Use `--device cpu` for CPU measurements. These measurements need no robot assets.
Use `--waypoint-counts 2` to measure the linear-path solver. Comparison samples
use asymmetric interior time fractions to avoid symmetric acceleration jumps;
trajectory regressions separately check endpoints and right-interval ownership.

## NumPy examples and interval bounds

Run the example:

```bash
./scripts/run.sh python3 examples/python/trajectory/toppra_retiming.py
./scripts/run.sh python3 examples/python/trajectory/toppra_retiming.py --plot
```

For an interactive Viser view of the joint path, playback cursor, velocity and
acceleration traces, and live constraint utilization:

```bash
./scripts/run-python-toolkit.sh python3 \
  examples/python/visualization/toppra_viser.py --autoplay --loop
```

To animate the TOPPRA result on the full Marvin URDF, including both arm paths
and all visual meshes:

```bash
./scripts/run.sh python3 \
  examples/python/visualization/toppra_robot_viser.py \
  --urdf /path/to/robot.urdf --autoplay --loop
```

Trajectory charts are separated into left- and right-arm tabs. Their compact
`J1`–`J7` legends use consistent colors and include a mapping table to the full
URDF joint names. Click a legend entry to isolate one curve.

Pass either `--asset-root` with a `--profile`, or an explicit `--urdf` path.
The compatibility spellings `--urdf-path` and `--urdf_path` are also accepted.
When launched directly from a built source checkout, the example automatically
enters `scripts/run.sh`.

### Grid and timing checks

The path interpolator is a joint-space natural cubic spline. Each interval uses
analytic extrema of the path derivative to bound velocity, and Bernstein
coefficients of the quadratic acceleration polynomial to bound acceleration.
These bounds cover the whole interval and both sides of each knot. They are
conservative and do not guarantee the globally shortest continuous trajectory;
increasing `grid_size` can reduce that conservatism. The default grid subdivides
each spline segment, targeting spacing no greater than `1 / (grid_size - 1)`
up to roundoff, and includes every spline knot. Its actual count may exceed
`grid_size`, which must be an integer of at least two. This avoids tiny intervals
caused by merging nominally coincident uniform-grid and spline knots. The
changed default discretization can change durations; it preserves path geometry
and continuous limit enforcement. Custom grid endpoints within
`1e-12` of 0 and 1 are canonicalized to those exact values without modifying the
input; interior gridpoints must remain inside the path domain. Custom points
within `8 * float64 epsilon` of a spline knot are replaced by that exact knot.
Distinct spline knots are always retained. `ToppraResult` checks speed,
acceleration and time consistency in blocks to bound temporary storage.
It rejects nonfinite changes in squared speed or integrated distances.
Near a stop, its dynamics residual is compared against the scale of all terms
in the interval equation, so changing time units does not turn cancellation
roundoff into a spurious validation failure.

### Interval constraints and reachability

For two adjacent squared path speeds `x` and `y`, NumPy stores each
acceleration constraint once as `|a*x + b*y| <= 1`. It orients the coefficients
so `b >= 0` and uses the two sides of the same strip to compute upper and lower
bounds. The velocity limit bounds each speed independently. NumPy can omit
a strip when these limits alone guarantee slack in every interval. If every
strip has slack, the solver can intersect adjacent velocity caps directly.
It still checks the resulting profile across the path.

NumPy predicts each node's speed to evaluate many transitions together.
The forward pass starts with the prescribed speed. At later nodes it uses
the smaller of the backward cap and the preceding interval's velocity
limit. On long acceleration or braking ramps it can follow one estimated
limiting strip per interval, including after a change in the local speed cap.
Both passes check the retained strips and reuse a transition only for an
exact input match. A changed speed requires a new check of the adjacent
transition. The solver propagates remaining changes in order and checks
possible stops with the original caps.

A moving endpoint may require positive lower bounds over many intervals.
For `a < 0`, negating the lower bound gives the same backward recurrence as
the upper bound. NumPy can use that recurrence twice, tightening the upper
caps for `a >= 0` once the lower bounds are known. If the bounds cross, the
solver repeats the intersections in order to handle rounding and identify
the first infeasible step in the backward pass.

### Spline and projection storage

For long paths, NumPy can fit the natural cubic spline by solving groups
of tridiagonal rows together. It verifies each group's input against the
preceding group's final row bit for bit. A mismatch triggers a sequential
solve of that group before the next input is checked.

Joints with identical coordinates at every waypoint still have their
limits validated and appear in every sample. They contribute no timing
constraints. When most joints are stationary, NumPy can fit the spline
to just the moving joints and restore the original column order at sampling
time. Chord lengths still use the complete waypoint vectors.

For large float64 projections, adding `b` to `a` leaves every pair determinant
unchanged. The reciprocal of any pair's speed-squared bound is therefore at
most `max(abs(a + b))`. When the velocity constraint already gives a tighter
bound, NumPy can skip all pairs in the interval. Otherwise each strip with
`b > 0` gives an interval for `-y/x` at the current positive bound on `x`.
Only pairs whose lower and upper endpoints can meet or cross can tighten it.

Both tests include a rounding allowance. Small problems, uncertain candidates
and coefficients outside the guarded range use complete pair elimination.
This fallback still takes quadratic work in the number of strips. It visits
blocks of up to 128 strips per side, bounding the temporary pair arrays even
for a single wide interval. Exact difference strips can skip determinants
known to cancel to zero.

After construction the trajectory retains the spline and the immutable timing
snapshot. It shares the snapshot's grid and releases the grid derivative arrays
and solver matrices. Large sample batches write directly into the returned
arrays in blocks. Each query owns its output buffers.

### Closely spaced grid nodes

Very close grid nodes can amplify a small dimensionless solver residual into a
larger physical acceleration error. The NumPy solver checks affected intervals
in acceleration-limit units and verifies any conservative timing repair across
the whole path. Very short intervals also receive this check. The rounding
budget includes uncancelled spline derivative terms and speed integration to
cover loss of precision near a stationary path derivative.
If such an interval distorts the reachable speed envelope, affected acceleration
rows also receive physical verification. Velocity caps remain checked directly,
and ordinary paths retain the original interval residual checks.
If a local plateau is insufficient, the repair also checks expanded plateaux
and interpolated squared speeds across uncertain neighborhoods, choosing the
shortest verified timing among these proposals and the original global blend.
Spline knots and requested endpoint speeds are retained. If no
verified timing can be found, it raises `ValueError` and asks for adjusted
gridpoints or waypoint spacing.

### Comparing revisions

Compare two revisions on identical custom grids with the included benchmark.

```bash
git show 9105c48:python/holistic_motion/trajectory/toppra.py > /tmp/toppra-old.py
python benchmarks/compare_toppra.py --baseline /tmp/toppra-old.py --rounds 30
```

The benchmark requires identical grids and checks that timing and sampled
motion are finite and agree within tolerance. It then alternates the two
versions and prints raw timings and medians for 1, 7,
and 32 joints, three grid sizes, and zero/nonzero terminal speeds. Use
`--waypoint-counts 2 12` to compare straight paths alongside the default
twelve-waypoint workload. Use `--dofs 32 64 --active-dof-counts 7` to measure
paths with seven moving joints and the remaining joints held fixed.
For fully moving high-DOF paths, use `--dofs 16 32 64 128`.
Comparison queries use asymmetric interior time fractions to avoid acceleration
jumps. Regression tests check endpoints and interval ownership separately.
The benchmark needs only NumPy.

Use `--grid-sizes 200 1024` to select the caller's grid sizes. The benchmark
includes a rest-to-rest case, so two-waypoint paths require at least three
grid points. The report includes the actual sizes after merging spline knots.
Add `--sample-count 4096`
to time sampling on already constructed trajectories. With `--memory`, each
operation runs three more times outside the timing loop. The `traced_bytes`
field reports median peak and retained allocations measured by `tracemalloc`
while the result is alive. These counts exclude existing input arrays and
do not measure process RSS.

## Native trajectory timing

Native `JointTrajectoryN`, `JointTrajectory`, `RnTrajectory`, and
`BaseTrajectory` constructors require real waypoint and limit arrays.
`CartesianLineTrajectory` likewise requires real start/end poses and limits.
Scalar query times, blend tolerances, minimum durations, and
`TrajectoryConstraints` limits must also be real. Sampling and report counts
reject complex inputs before integer conversion. Complex NumPy arrays,
object arrays, lists, and scalars raise `TypeError` before conversion. Rejected
`set_minimum_duration` calls preserve existing timing.

Native Bezier paths retain a reversing waypoint as a sharp linear join, even
with a positive blend tolerance. Double-S and trapezoidal timing stop there
before reversing direction. Quadratic blends use each corner's own control
point and normalized directions, so their tolerance scales with length units.
For fifth-degree Rn paths, a near reversal whose symmetric blend would be no
longer than the existing `1e-5` segment threshold also becomes a stopped linear
join. This preserves the waypoint instead of failing the whole trajectory.
Full waypoint debug strings are formatted only when debug logging is enabled.

The C++ `PathSegBezierCurve5th` segment uses the full tangent metric consistently
for its curve-length coefficients, including rotation for SE3 paths. The
Cartesian flag does not truncate tangent vectors to three entries. One- and
two-dimensional Rn segments therefore remain valid with that flag, and a straight
pure-rotation segment has the same path-length convention as a linear segment.

Fifth-degree Rn Bezier tangent, curvature, and torsion queries evaluate Bernstein
basis functions on successive control-point differences. This avoids the
cancellation introduced by expanded power-basis coefficients, especially after
division by a short segment's squared or cubed length. Exactly uniform control
increments therefore retain zero second and third derivatives without applying
a derivative cutoff, preventing artificial acceleration/jerk speed restrictions
on straight segments. Input/control-point rounding remains subject to ordinary
floating-point precision.

SE3 quadratic and fifth-degree curves compose exponential increments. Their
first derivative is the body twist `vee(Q.inverse() * dQ/ds)`, with linear
coordinates followed by angular coordinates. Curvature and torsion are the
first and second derivatives of that coordinate vector. Evaluation transports
earlier increments through subsequent factors and includes Lie-bracket terms
in the higher derivatives. Even a quadratic SE3 curve can have nonzero torsion.

The same convention applies to time derivatives: `GetVelocity` returns the body
twist, while `GetAcceleration` and `GetJerk` differentiate its coordinates.
Limits, state queries, and constraint reports use those quantities consistently.
These are not world-frame position derivatives; for example, world translation
velocity is `R * v`, and its acceleration is `R * (a + omega.cross(v))`.
Native curve limits remain sampled bounds, rather than analytic guarantees
between samples.

When adjacent blends meet, the test for a residual straight segment includes
the original waypoint magnitudes as well as the trimmed controls. This accounts
for cancellation near the origin, where a tiny coordinate residue can otherwise
acquire an arbitrary tangent and create a spurious timing phase. A positive
final leg is retained so the requested endpoint is still reached.

For valid segments with very large lengths, quadratic curvature and fifth-degree
third-derivative queries divide by the length in stages if its square or cube
overflows. This preserves representable nonzero derivatives that would otherwise
be lost through division by infinity. Ordinary lengths retain the existing
normalization calculation; constructor validity checks still apply.

Direct C++ queries on native linear and Bezier segments follow the path query
contract: non-finite parameters throw `std::invalid_argument`, and finite queries
on invalid segments throw `std::logic_error`. Valid segments still clamp finite
out-of-range parameters. Segment validity requires a finite start and end parameter
and a finite non-negative length. Zero-length quadratic Beziers are invalid;
zero-length linear segments remain valid constant configurations. Fifth-degree
segments reject non-finite endpoint derivative norms and overflowing control points.
Check `IsValid()` after construction before using a segment.

The fifth-degree segment's length solver avoids subtracting nearly equal terms
in the quadratic formula. It computes one root with a sign-aware numerator and
recovers the other from the product of the roots, preserving accuracy near a
linear equation. The existing near-linear threshold and larger-root selection
remain unchanged; non-positive or non-finite lengths are still rejected.

For native Double-S and trapezoidal trajectories, `state(t)` returns position,
velocity, acceleration, and jerk together. It shares one time-spline lookup and
one geometric-segment selection; batch sampling uses the same combined query.
Built-in linear and fifth-degree segments also share geometric derivative
evaluation. Custom segment subclasses retain their virtual scalar-query behavior.
Scalar queries remain available and include the same time scaling.

Python uniform sampling requires at least two samples and rejects counts whose
output array dimensions or byte sizes cannot be represented. Joint and Cartesian
batch sampling release the GIL during the C++ evaluation loop, allowing other
Python threads to run. Batch results are filled directly in independent, writable
NumPy buffers without copying an intermediate result matrix. Result allocation
and Python conversion still hold the GIL.

The C++ `PSpline` uses right-continuous internal knots and clamps finite queries
outside its time range. Knot snapping uses the local timestamp and adjacent
interval lengths, so a long trailing segment does not erase earlier short
segments. The tolerance scales with the actual timestamp, including clocks much
smaller than one second, without a fixed one-second floor. Non-finite query times throw `std::invalid_argument`. `PushBack`
returns false without changing the spline when the accumulated timestamp would
overflow or fail to advance in floating-point arithmetic.

Double-S endpoint-speed adjustment uses the minimum transition distance under
the acceleration and jerk bounds, with at most 64 bisection steps when needed.
A small velocity difference alone does not establish feasibility on a short
path. Phase durations are checked before integration; rounding-sized negative
zero-duration phases become zero, while larger negative phases are rejected.
Time-law interpolation also rejects backwards timestamps beyond rounding
tolerance. Corrected endpoint speeds can change the timing of existing paths.

Time-spline conversion retains every positive-duration phase, including phases
shorter than 10 microseconds. Dropping a short acceleration or jerk phase would
change the final state and elapsed time. Large time-scale factors are applied
stepwise to derivatives to preserve representable small values; a duration
update that would overflow is rejected without changing the previous scale.
The chain rule also uses stepwise products when squaring or cubing scalar speed
would overflow or underflow, preserving finite geometric derivative products.
The mixed jerk term combines its scalar factors once; products outside the
normal range are evaluated with separate binary exponents, so a large curvature
or tiny scalar product does not lose a representable result.

Native constraint reports form sample times from normalized fractions, avoiding
intermediate overflow for large finite durations. Construction-time limit
sampling also normalizes interval lengths before choosing a sample count, so
subnormal durations do not require a time step that rounds to zero. Continuity
diagnostics evaluate each adjacent phase at its exact local endpoint and use
the geometric side approached by that phase. Normal derivative changes over a
finite sampling offset therefore do not become reported jumps, even with high
jerk or a large accumulated clock. Peak limits still summarize discrete samples
and phase endpoints; they do not certify continuous-time bounds.

Constraint reports reject sampled states containing non-finite positions or
derivatives with `std::runtime_error` (`RuntimeError` in Python), so a NaN cannot
be silently omitted from a peak calculation. If acceleration or jerk utilization
overflows during construction-time limit enforcement, its square or cube root
is computed by taking roots before dividing. A finite time-scale factor is not
rejected merely because the unrooted ratio overflows. Finite acceleration and
jerk ratios are reduced to their maxima before taking roots, avoiding repeated
root evaluations at each sample. Finite reciprocal limits are reused in vector
reductions; unrepresentable reciprocals or products retain division-based
fallbacks. These arithmetic changes preserve the sampling grid, though rounding
can change the last bits of the resulting scale.

For paths consisting entirely of linear segments, trajectory queries retain
the geometric segment that owns each time phase. Near a stopped corner, the
path position can round to the corner before the incoming phase has ended;
velocity, acceleration, and jerk still use the incoming segment's direction.
At the time knot, the spline's existing right-continuous rule selects the next
phase. Scalar, combined, and batch queries use this same selection after time
scaling. Blended paths also retain the owner of a monotone linear phase when
both endpoint states identify that line and fit its geometric span within
coordinate roundoff bounded by the neighboring segment lengths. Ambiguous
phases and phases spanning curves still locate geometry by path position.
At a direct line-to-line stop, the final incoming phase retains its line even
when its terminal state is also the next line's initial state. This prevents a
rounded final displacement from switching the derivative direction early.
Corrected derivative peaks can
reduce the global slowdown previously caused by a mismatched segment direction.

Trapezoidal profile generation also retains every positive acceleration,
constant-speed, and deceleration phase, including phases shorter than the
geometric tolerance. Ramp signs follow the actual endpoint-to-target speed
change. Cruise duration comes from the distance left after both ramps, including
cases where a scalar endpoint speed exceeds the internal speed cap. This keeps
phase integration consistent with reported endpoint positions and velocities;
the subsequent global limit enforcement still applies.

Converting trajectory phases to a time spline validates position, velocity,
acceleration, and jerk in every phase state, including the terminal state and
zero-duration transitions. A nonfinite value invalidates the entire conversion
and returns an empty spline, even after valid earlier phases. Finite zero-duration
transitions retain their existing handling.

At the path level, `PathBase::GetPathSegmentAtS` and the configuration,
tangent, curvature, and torsion queries reject NaN and infinite parameters with
`std::invalid_argument`. Finite out-of-range parameters remain clamped, and
internal boundaries select the following segment. Segment lookup by parameter
or index returns `nullptr` for an invalid path, even if it retains segments;
geometry queries on that path throw `std::logic_error`.

A nonfinite path position produced internally by a trajectory remains an
evaluation error (`std::runtime_error`). Constraint reports propagate that
error, while limit enforcement marks the trajectory invalid and fails.

For a distance too short to reach the requested scalar endpoint speed,
trapezoidal timing uses distance divided by average endpoint speed. This avoids
losing elapsed time when the velocity difference rounds to zero. Short
decelerations retain their requested endpoint speed and use the required
acceleration before global slowing. An unrepresentable end timestamp is
rejected before publishing phase states or changing the requested end speed.

For trapezoidal timing below the speed cap, ramp durations use a rationalized
distance formula instead of subtracting nearly equal speeds. Nonzero endpoint
speeds therefore do not erase travel time on a short interval. A peak exactly
at the cap follows the capped calculation, retaining constant-speed travel.
Peak-speed calculation uses a scaled norm when squared intermediates overflow
or become subnormal.

Convex Double-S profiles with no cruise use a closed form for rest-to-rest
motion, or solve monotonically for the speed increment above the larger
endpoint. This avoids fourth-power intermediates and repeated reductions of
the acceleration limit. Root-before-ratio ramp calculations preserve finite
durations across wide coordinate scales. If the peak rounds to an endpoint,
the solver fits a one-sided transition while checking the achieved speed
change and keeping acceleration and jerk within their configured limits.
An equal-speed interval can instead remain a cruise. Endpoint speeds that
cannot be reached within the available distance still require adjustment and,
for an adjusted entry speed, upstream backtracking. Zero-length scalar
profiles are rejected; above-cap concave profiles retain their separate logic.

Trapezoidal phases are published only after the complete profile passes finite
state and timestamp checks. If a positive phase cannot advance its timestamp
while changing position or materially changing velocity, it must either be
represented by a valid replacement or fail with an empty result. A phase whose
displacement is within 64 machine epsilons of
the path interval length and whose speed change meets the same relative bound
on its endpoint speeds may be omitted as rounding noise, retaining the current
state. This permits adjacent
segment speed caps to differ by a few ulps without using an absolute tolerance
that could erase real motion in small units. Double-S and trapezoidal step
integration skip the cubic position
term when jerk is zero, avoiding a NaN from zero times an overflowing time cube.

An unrepresentable initial or final trapezoidal ramp can be merged with its
adjacent cruise as a constant-acceleration phase. Its duration follows distance
divided by average endpoint speed, and acceleration uses the actual difference
between the stored timestamps. This carries the velocity change without a jump
at a duplicate timestamp. The replacement must meet the acceleration bound,
reproduce displacement within the existing relative roundoff budget, and keep
the time correction within timestamp roundoff plus the change implied by the
actual average-speed difference. That correction need not be small relative
to the original cruise duration. Both boundary ramps can share one replacement.
Missing cruise time, nonfinite states, or a replacement exceeding these timing,
displacement, or acceleration bounds still fail transactionally.

If merging cannot meet the displacement budget and the planned peak exceeds
both endpoint speeds, the solver can retry once with the faster endpoint as
its peak. This removes the unrepresentable speed excursion while preserving
boundary velocities and the original limits. Every replacement phase is checked
against the same displacement budget using its stored timestamps.

When these repairs fail for a collapsed ramp beside a cruise, the solver can
fit two constant-acceleration phases on neighbouring representable timestamps.
It retains the requested endpoint positions and velocities, solves their shared
velocity from the represented durations, and accepts only candidates meeting
the original displacement, speed, acceleration, and timing budgets. The bounded
search changes either candidate timestamp by at most four floating-point steps;
unrepresentable motion still fails without publishing a partial result.

Double-S also validates all phase states before publishing a profile or adjusted
endpoint speeds. A phase whose timestamp cannot advance must leave position,
velocity, and acceleration unchanged; otherwise generation fails with an empty
result and preserves the requested speeds. Zero-duration transitions retain the
eight-state layout used by backtracking. At a triangular ramp boundary, an
unrepresentable constant-acceleration plateau may retain only its jerk switch
when its duration is within the propagated rounding bound from the ramp time
and endpoint-speed uncertainty divided by acceleration. Position changes are
bounded by 64 machine epsilons times the path interval length, velocity uses
the same relative bound on its endpoint speeds, and acceleration must remain
unchanged. The stored state then remains exactly unchanged
at the shared timestamp. Moving jerk phases and meaningful plateaus still fail
when their timestamps collapse. A valid profile requiring a reduced
start speed is still available for propagation to preceding segments, while an
empty failed profile stops backtracking immediately.

After backtracking, Double-S aligns the following profile using elapsed phase
times and a validated constant-speed bridge. A zero-length bridge requires no
division by speed, so stationary joins remain finite. Alignment rejects a
positive gap without forward speed, timestamp overflow, or a collapsed phase
that changes position, velocity, or acceleration. All new timestamps are
validated before replacing the originals. Tiny negative position gaps within
integration roundoff are treated as zero instead of creating backward travel.

Nonzero-jerk position integration falls back to mantissa/exponent scaling when
the time cube or its product with jerk overflows or underflows into the subnormal
range or zero. This
retains a representable cubic displacement even when an intermediate is outside
the floating-point range. Ordinary inputs keep the original arithmetic, and
zero jerk still skips the cubic term. A true displacement overflow remains
nonfinite and is rejected by profile validation. This fallback applies to the
cubic position term.

The quadratic contributions to position and velocity also use exponent scaling
when intermediate products leave the normal range. This avoids losing a tiny
acceleration or jerk when it is halved before multiplication by a large time.
Ordinary inputs keep the existing multiplication order. True overflow remains
nonfinite; the linear terms and the addition of integration terms retain their
existing formulas.

Curve-speed sampling validates the parameter interval and sampled tangent,
curvature, and torsion. Invalid intervals or nonfinite derivatives return zero
admissible speed, causing trajectory construction to fail. Segments longer than
40.96 use at most 4096 normalized sampling intervals so changing coordinate
units cannot create unbounded preliminary work. Shorter segments retain the
0.01 step (or their full length if shorter), and both grids include the exact
endpoint. A step that cannot advance the stored path parameter is rejected
instead of looping indefinitely. The composed trajectory still receives its
separate joint-limit check.

Every finite nonzero derivative contributes to the sampled speed bound, even
below the geometric tolerance: a small derivative can still matter for a tighter
joint limit. Curvature and torsion bounds take square or cube roots before
division when the direct limit-to-derivative ratio overflows or underflows.
Ordinary ratios retain the existing arithmetic. These remain sampled bounds;
the subsequent global limit enforcement still applies.

Near-duplicate filtering applies to interior waypoints. The requested final
position is retained even when its last leg is shorter than the geometric
tolerance; positive linear legs keep their normalized path tangent. The Python
constructor also accepts distinct two-point motions below that tolerance;
exactly repeated points still do not define a moving trajectory. Blends
smaller than that tolerance are disabled before trimming either neighboring
line, so suppressing a blend does not leave a positional gap.
Path-length norms use a stable weighted fallback when intermediate squares lose
range. Exceptional weighted components are accumulated at a common binary scale
before rounding, retaining a representable norm even if individual components
would round to zero. Quadratic curvature likewise uses successive divisions when
length squared overflows, underflows, or becomes subnormal, retaining representable
derivatives. Bezier construction also rescales exceptional direction and
coordinate norms, and solves the quintic length equation in chord-length units
when its raw coefficients overflow. Connection roundoff is scaled before
restoring a coordinate norm that would overflow. This preserves finite path segments and
the requested endpoints at large coordinate scales. Quintic curvature controls
apply the curvature before a potentially overflowing length square.

For time phases contained in one linear geometric segment, limit enforcement
evaluates the endpoints and any interior zero of scalar acceleration. These
are the possible extrema of the quadratic velocity, linear acceleration, and
constant jerk, avoiding a dense uniform time grid. A monotonicity check also
identifies these phases inside blended paths. A monotone time phase spanning
several geometric segments is split at their boundaries by inverting the actual
time spline. Each curved subinterval receives time-proportional sampling with
at least 65 checks, exposing short-curve peaks even inside a long shared time
phase. Linear subintervals retain the analytic extrema checks. Custom nonmonotone
phases use the dense fallback. Curved-path checks remain sampled bounds rather
than a proof of continuous constraint satisfaction.

Before constructing either profile, a group of curves shares a join speed
bounded by the velocity caps of both adjacent lines. This resolves rounded
curve/line cap disagreements without increasing either cap.

Double-S treats an endpoint speed above a neighboring segment cap by at most
128 machine epsilons (relative to that speed) as the same numerical cap. It
preserves that endpoint instead of backtracking through preceding segments;
the comparison always uses the original cap, so the allowance cannot accumulate
across endpoints. Larger differences still reduce the speed and backtrack,
and global joint-limit enforcement still applies to the composed trajectory.

Trapezoidal timing uses the same original-cap comparison with a relative budget
of 256 machine epsilons. This preserves nearly equal curve/line endpoint speeds
without creating unrepresentable acceleration ramps. The composed trajectory
still receives the global joint-limit check.

A reduced Double-S entry speed is propagated to preceding phases even for the
final segment; otherwise the curve-to-line join would have a velocity jump.
Backtracking uses the segment's configured acceleration capacity, including
when the original profile was a pure cruise with zero observed acceleration.
Roundoff-sized triangular acceleration plateaus are removed before integration,
so rebasing them at a later timestamp cannot create state changes at zero time.

For a reproducible numerical audit with dense local sampling and phase-join
continuity checks, run:

```bash
PYTHONPATH=build/install python benchmarks/trajectory_audit.py \
  --seed 20260925 --cases 3000 --samples 2001 \
  --phase-samples 101 --check-continuity
```

Add `--distribution stress` for unequal segment lengths, nearly collinear
points, near reversals, and wider per-joint limits, up to 32 dimensions. Each
shape is exercised with both profiles. Replay a failure with the same
`--distribution`, `--seed`, and `--case-index`. The JSON output includes complete
inputs for the first ten examples of each failure kind and separates
construction rejections from sampled invariant failures;
either makes the command exit with status 1. These checks are diagnostics, not
a proof of continuous feasibility.

`--check-continuity` also checks the native report's velocity-continuity flag
and, for Double-S, its acceleration-continuity flag. Finite-offset comparisons
use the actual elapsed floating-point time, which can differ from the requested
offset on a long trajectory clock.

To isolate native report diagnostics across wider coordinate scales, run:

```bash
PYTHONPATH=build/install python benchmarks/trajectory_report_audit.py \
  --seed 20261015 --cases 100000
```

This tool rescales stress-distribution geometry, limits, and blend tolerance
together by factors from `1e-2` to `1e4`. It requests only three uniform samples
plus the report's phase endpoints; it is not a dense physical-feasibility audit.
JSON distinguishes construction rejections, report errors, and continuity
flags, includes the NumPy version, and retains the first ten full inputs of
each failure kind. Any failure returns status 1. Replay with the same NumPy
version, `--seed`, and `--case-index`.

Use `trajectory_audit.py --distribution rescaled-stress` with the same seed and
NumPy version to check these exact inputs with dense samples and continuity
checks. For example, append `--samples 20001 --phase-samples 1001
--check-continuity --case-index 82082 --seed 20261030` to replay the rounded-stop
geometry regression. An incoming line keeps its phase when a rounded negative
velocity minimum can travel backwards only within the existing geometric
roundoff budget; larger reversals still require position-based geometry lookup.

Nonzero C++ boundary speeds remain subject to profile feasibility. If the first
segment requires reducing the requested initial speed, construction fails without
attempting to backtrack beyond the beginning. A concave profile whose two endpoint
speeds exceed its scalar cap is also rejected when it lacks room to reach that
cap; the unsupported short-valley case must not publish an incorrect end state.
