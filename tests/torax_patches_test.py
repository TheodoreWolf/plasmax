"""Regression tests for plasmax's process-wide TORAX workarounds."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from torax._src.geometry import eqdsk as eqdsk_lib
from torax._src.neoclassical.formulas import redl

import plasmax  # noqa: F401  # Applies the process-wide TORAX patches.


def _upstream_redl_alpha(
    trapped: jax.Array, collisionality: jax.Array, charge: jax.Array
) -> jax.Array:
    alpha_zero = -((0.62 + 0.055 * (charge - 1)) / (0.53 + 0.17 * (charge - 1))) * (
        (1 - trapped)
        / (1 - (0.31 - 0.065 * (charge - 1)) * trapped - 0.25 * trapped**2)
    )
    return (
        (alpha_zero + 0.7 * charge * trapped**0.5 * jnp.sqrt(collisionality))
        / (1 + 0.18 * jnp.sqrt(collisionality))
        - 0.002 * collisionality**2 * trapped**6
    ) / (1 + 0.004 * collisionality**2 * trapped**6)


@pytest.mark.parametrize("stacked", [False, True])
def test_redl_alpha_preserves_forward_values_and_nonzero_axis(stacked: bool) -> None:
    inputs = (
        jnp.asarray([0.0, 1e-8, 0.2, 0.4]),
        jnp.asarray([5.0, 0.1, 1.0, 3.0]),
        jnp.asarray([1.5, 1.2, 1.8, 2.0]),
    )
    if stacked:
        inputs = tuple(jnp.stack([value, value * 1.1]) for value in inputs)
    actual = jax.jit(redl.calculate_alpha)(*inputs)

    np.testing.assert_allclose(
        actual, _upstream_redl_alpha(*inputs), rtol=1e-6, atol=1e-7
    )
    assert np.all(np.asarray(actual[..., 0]) < -0.5)


def test_redl_alpha_zero_jvp_and_vjp_are_zero() -> None:
    inputs = (
        jnp.asarray([0.0, 0.1, 0.3]),
        jnp.asarray([5.0, 0.1, 1.0]),
        jnp.asarray([1.5, 1.2, 1.8]),
    )
    zeros = tuple(jnp.zeros_like(value) for value in inputs)
    _, tangent = jax.jit(lambda *x: jax.jvp(redl.calculate_alpha, x, zeros))(*inputs)
    cotangents = jax.jit(lambda *x: jax.vjp(redl.calculate_alpha, *x)[1](zeros[0]))(
        *inputs
    )

    np.testing.assert_array_equal(tangent, zeros[0])
    for cotangent in cotangents:
        np.testing.assert_array_equal(cotangent, zeros[0])


def test_redl_alpha_retains_axis_collisionality_and_charge_derivatives() -> None:
    with jax.enable_x64(True):
        inputs = (
            jnp.asarray([0.0, 0.1, 0.2, 0.4]),
            jnp.asarray([5.0, 0.1, 1.0, 3.0]),
            jnp.asarray([1.5, 1.2, 1.8, 2.0]),
        )
        directions = (
            jnp.asarray([[0.0, 0.1, -0.2, 0.3], [0.0] * 4, [0.0] * 4]),
            jnp.asarray([[0.2, -0.1, 0.3, -0.2], [1.0, 0, 0, 0], [0.0] * 4]),
            jnp.asarray([[0.1, 0.1, -0.2, 0.3], [0.0] * 4, [1.0, 0, 0, 0]]),
        )
        cotangent = jnp.asarray([1.0, -0.3, 0.5, 0.8])
        tangents = jax.jit(
            jax.vmap(lambda *d: jax.jvp(redl.calculate_alpha, inputs, d)[1])
        )(*directions)
        gradients = jax.jit(lambda *x: jax.vjp(redl.calculate_alpha, *x)[1](cotangent))(
            *inputs
        )
        expected_gradients = jax.vjp(
            _upstream_redl_alpha, *(value[1:] for value in inputs)
        )[1](cotangent[1:])
        for actual, expected in zip(gradients, expected_gradients, strict=True):
            assert np.isfinite(np.asarray(actual)).all()
            np.testing.assert_allclose(actual[1:], expected, rtol=1e-12, atol=1e-12)
        # The axis alpha value depends on nu_i_star and Z_eff, even though its
        # sqrt(f_trap) contribution is exactly zero.
        assert np.all(np.abs(np.asarray(tangents[1:, 0])) > 1e-3)
        for index in range(3):
            direction = tuple(value[index] for value in directions)
            reverse_projection = sum(
                jnp.vdot(gradient, delta)
                for gradient, delta in zip(gradients, direction, strict=True)
            )
            for step in (1e-3, 1e-4, 1e-5):
                plus = redl.calculate_alpha(
                    *(
                        value + step * delta
                        for value, delta in zip(inputs, direction, strict=True)
                    )
                )
                minus = redl.calculate_alpha(
                    *(
                        value - step * delta
                        for value, delta in zip(inputs, direction, strict=True)
                    )
                )
                difference = (plus - minus) / (2 * step)
                np.testing.assert_allclose(
                    tangents[index], difference, rtol=1e-6, atol=1e-9
                )
                np.testing.assert_allclose(
                    reverse_projection,
                    jnp.vdot(cotangent, difference),
                    rtol=1e-6,
                    atol=1e-9,
                )


def test_eqdsk_sign_convention_coerces_empty_limiter_arrays_to_none() -> None:
    empty = np.array([], dtype=float)
    non_empty = np.array([1.0, 2.0], dtype=float)
    base = {
        "psi": np.zeros((2, 2)),
        "psibdry": 1.0,
        "psimag": 0.0,
        "cplasma": 1.0e6,
        "bcentre": 5.0,
        "pprime": np.array([-1.0, -1.0]),
        "ffprime": np.array([-1.0, -1.0]),
    }

    coerced = eqdsk_lib._enforce_torax_sign_convention(
        {**base, "xlim": empty, "zlim": empty}
    )
    assert coerced["xlim"] is None
    assert coerced["zlim"] is None

    preserved = eqdsk_lib._enforce_torax_sign_convention(
        {**base, "xlim": non_empty, "zlim": non_empty}
    )
    np.testing.assert_array_equal(preserved["xlim"], non_empty)
    np.testing.assert_array_equal(preserved["zlim"], non_empty)
