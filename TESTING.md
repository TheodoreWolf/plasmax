# Testing plasmax

The test suite protects the installed environment contract, configuration
metadata, and JAX behavior. It does not require a nominal controller to keep
every physical environment alive: a disruption or solver termination is a valid
control outcome.

## Commands

```bash
# Full library suite, including integration tests.
uv run pytest

# Unit and fast regression tests only.
uv run pytest -m "not integration" tests/

# Unit and fast regression tests with coverage report.
uv run pytest -m "not integration" --cov tests/

# Slow specialised integration checks, including the TGLFNN canary.
uv run pytest -m integration tests/

# Full environment trajectory benchmark (134 cases).
uv run python benchmarks/env_trajectory.py run

# One of the seven CI trajectory groups.
uv run python benchmarks/env_trajectory.py run --group iter-hybrid

# Lint all installed and clone-only code.
uv run ruff check .
```

Tests use pytest. Test classes use `Test*` or `*Test` names, such as
`PlasmaxEnvTest`, with pytest fixtures or `setup_method`/`setup_class`.

## Test tiers

The fast suite contains behavior, schema, reward, wrapper, control, collection,
and packaging regressions. Prefer the packaged `mock/circular/smoke` environment
with the `mock` backend for these tests.

The default pytest configuration includes tests marked `integration`. Focused
STEP, KSTAR, and fixed-duration contracts remain in the fast suite.
Slow specialised checks, including external-reference parity and one
representative `tglfnn_nr` canary, use `@pytest.mark.integration`. CI runs them
in one integration job, separate from the fast suite.

The dedicated environment trajectory workflow owns the complete
environment/backend/variant matrix. It divides that benchmark into 14
duration-balanced parallel shards; pytest does not repeat this matrix.

Commit only tests that test the package directly; they live in `tests/`. Any
test that does not test the package directly goes in the gitignored
`local_tests/` folder. That includes quick sanity checks written while working
on a change, even when they exercise the package: commit a package test only
when it protects a contract described in this file. Committed tests do not
import clone-only code from `agents/`, `training/`, `scripts/`, `tools/`, or
`benchmarks/`. The one exception is `tests/env_trajectory_test.py`, which covers
the benchmark that the trajectory workflow runs on every pull request. Plain
`uv run pytest` collects only `tests/`; run local tests with
`uv run pytest local_tests/`.

Study tests live beside their code in the ignored local `experiments/tests/`, so
fresh clones and CI do not run them. Standalone plotting tests live in ignored
`plotting/tests/` and run only when that local workspace is available; historical
tests under its `_archive/` subdirectory are excluded from collection.

## Environment trajectory benchmark

The trajectory benchmark is a user-facing diagnostic rather than part of the
pytest suite. Run the full 134-case matrix with:

```bash
uv run python benchmarks/env_trajectory.py run
```

It prints progress while each case runs, followed by a complete timing table,
and writes the machine-readable result to
`outputs/env_trajectory_results.json`. The result is updated after every case,
so partial information remains available if a later case fails.

For a quicker local check, select one or more environments, backends, or
variants. For example:

```bash
uv run python benchmarks/env_trajectory.py run \
  --environments iter/hybrid/flattop \
  --backends cgm \
  --variants realistic
```

You can also run one of the seven semantic groups locally, for example:

```bash
uv run python benchmarks/env_trajectory.py run --group iter-hybrid
```

Or run one of the duration-balanced CI shards directly with
`--shard-index 1 --shard-count 14`.

The two timings have deliberately narrow meanings:

- `creation_seconds` measures `plasmax.make` plus the selected wrapper composition;
- `first_trajectory_seconds` measures initialization, first JAX compilation,
  and the zero-action trajectory to its first boundary.

These are useful for inspecting changes on the same machine, but timings from
different machines are only advisory. The benchmark excludes the expensive
`tglfnn_nr` backend and the standalone KSTAR world model.

GitHub Actions runs the same matrix in 14 duration-balanced parallel shards
whenever environment, benchmark, or dependency files change. Successful runs
on `main` store a JSON baseline as a workflow artifact. Pull requests run the
benchmark once, compare it with that stored baseline, and show a compact report
in the workflow summary; the complete JSON remains downloadable. Behavior and
large timing differences are warnings for review. Broken, missing, incomplete,
or invalid results make the report check fail.

## Behavioral assertions

Test caller-visible behavior rather than private implementation details. A test
name should state the contract it proves, and a passing test must exercise that
contract without a conditional assertion path.

Use NumPy's testing helpers for arrays:

- `np.testing.assert_allclose` for floating-point behavior, always with explicit
  `atol` and `rtol`;
- `np.testing.assert_array_equal` for exact arrays, masks, integer values, and
  reproducibility checks;
- `chex.assert_trees_all_close` for complete JAX pytrees;
- ordinary `assert` for Python scalars and structural relationships;
- `pytest.raises(..., match=...)` for errors, including a stable message fragment.

Shape, dtype, finiteness, or “did not raise” is sufficient only when that is the
named contract. Otherwise assert an expected value, algebraic relationship, or
directional response.

## JAX contracts

Use typed `jax.random.key(...)` values at the public Envelope boundary. Seed
tests explicitly and compare same-key executions for deterministic behavior.
Important reusable properties include:

- pytree flatten/unflatten round trips for `EnvState`, `ControlInputs`, and
  `TrajectoryStep`;
- eager/JIT equality for environment and reward calls;
- vmapped results matching stacked scalar calls;
- `collect_episode` retaining the first terminal transition and masking padding;
- the public reward boundary remaining float32 while internal TORAX precision
  remains unchanged.

Avoid compiling the same expensive call twice unless a test specifically proves
JIT/eager parity.

## Configuration and task metadata

Every leaf task YAML must specify `task.reward`.
Tests cover:

- the phase-appropriate reward for every leaf task;
- KSTAR's native reward values and finite gradients at the target, with the
  squared-error floor applied before the square root;
- loader inheritance when reward is omitted;
- string and callable reward overrides;
- stable built-in squareplus for ordinary transitions and its logarithm for
  disruption, including gradients for large negative scores;
- zero value and reward-branch gradient for solver-failure and invalid-state
  built-in rewards;
- custom rewards receiving `(state, action, next_state, termination_code)` and
  returning the final reward without an environment transformation;
- nonfinite rewards passing through the float32 cast without changing termination;
- bare construction plus explicit realistic/oracle composition;
- wrapper default resolution and persistent physics updates/reset behavior.

Keep eager, JIT, vmap, scan, and gradient contracts covered with ordinary JAX
transformations. Reward finiteness is an evaluation diagnostic, not an assertion
inside simulator arithmetic. Invalid-state rollback does not guarantee finite
gradients through a failed solve.

Initialization tests cover all task references from an unrelated working
directory, typed YAML loading, numeric/scientific notation, stable serialization,
and the four-significant-figure rounding bound. Compare to explicitly rounded
source values, including STEP composition at both cell and face locations.
Cold ramp-up profiles must contain no inherited hot points. Hybrid's settled
flat-top and its hot ramp-down must remain distinct.

Snapshot reconstruction checks preserve profiles, confinement mode, smoothed
energy derivatives, and destination-owned time, geometry, and transport state.
KSTAR checks its rounded reset and continuous-action first-step values, unchanged
model-forward parity, NeoRL2 rollout parity at matching physical actuators,
seeded target sampling, and JIT/vmap/scan and action-gradient contracts. Focused
initialization integration checks run with:

```bash
uv run pytest tests/phase_initialization_test.py -m integration
```

## Environment and wrapper regressions

Keep direct tests for controls, rewards, loaders, wrappers, collection, STEP,
KSTAR, fixed-duration stepping, and TORAX reference parity.
Invalid-state regressions must preserve the entire input core `EnvState`,
including its timestamp and previous action, and derive the returned observation
from it. Check that termination and attempted-step diagnostics survive rollback,
built-in rewards remain zero, and custom rewards receive the fallback state,
attempted clipped action, and original termination code. The terminal transition
remains valid for collection and metrics; wrapper RNG and history behavior is
unchanged.

Wrapper regression tests specifically protect:

- action history initialized from configured actuator setpoints;
- elapsed time measured from episode start;
- action rescaling at `-1`, `0`, and `1` and its inverse round trip;
- termination taking precedence over truncation at a coincident boundary.

Do not add new sensor-noise validation tests, statistical noise acceptance
tests, reset positivity/quasineutrality gates, or physical-trajectory acceptance
tests. Per-transition physics randomization remains part of the existing
contract and should retain its current sampling tests.

## Distribution tests

There are none. CI builds a wheel and a source distribution and runs `twine
check` on them; nothing installs or exercises the built artifacts.

```bash
uv build
uvx --from "twine==6.2.0" twine check dist/*
```

## Avoid testing

- Private helpers solely to mirror implementation structure.
- TORAX, JAX, Envelope, or Rejax behavior that plasmax does not wrap or depend on.
- Plot pixels; test the data passed to a renderer.
- A controller's ability to prevent disruption as a prerequisite for testing an
  environment transition.
