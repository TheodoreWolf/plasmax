"""Runtime patches to TORAX for plasmax's JAX-transformed usage.

Imported for its side effects at the top of ``plasmax/__init__.py`` so the
patches are in place before any geometry/env is built. Each patch is a minimal
shim around a TORAX behavior that conflicts with plasmax's runtime semantics.

Currently patched:

``redl.calculate_alpha`` — Redl's bootstrap coefficient takes a square root of
the trapped fraction, which is zero at the magnetic axis. Guarding that operand
preserves the coefficient's dependence on collisionality and charge while
avoiding the singular trapped-fraction derivative.

``eqdsk._enforce_torax_sign_convention`` — TORAX v2 validates optional
``xlim``/``zlim`` limiter coordinates as non-empty ``NumpyArray1D | None``, but
``eqdsk`` returns length-0 arrays for valid G-EQDSK files without a limiter
(``nlim == 0``). Coercing empty limiter arrays to ``None`` lets those files
validate without altering the vendored equilibrium.
"""

import jax
import jax.numpy as jnp
from torax._src.geometry import eqdsk as _eqdsk
from torax._src.neoclassical.formulas import redl as _redl_formulas

_original_enforce_sign = _eqdsk._enforce_torax_sign_convention


def _enforce_sign_empty_limiter_safe(data):
    """Coerce empty G-EQDSK limiter arrays (nlim=0) to None for EQDSKData."""
    result = dict(_original_enforce_sign(data))
    for key in ("xlim", "zlim"):
        value = result.get(key)
        if value is not None and len(value) == 0:
            result[key] = None
    return result


def _calculate_redl_alpha_axis_safe(
    f_trap: jax.Array, nu_i_star: jax.Array, Z_eff: jax.Array
) -> jax.Array:
    """Evaluate Redl's coefficient without differentiating sqrt(0) on axis."""
    alpha_0 = -((0.62 + 0.055 * (Z_eff - 1)) / (0.53 + 0.17 * (Z_eff - 1))) * (
        (1 - f_trap) / (1 - (0.31 - 0.065 * (Z_eff - 1)) * f_trap - 0.25 * f_trap**2)
    )
    # Only the square-root term has a fixed axis value; alpha itself still
    # depends on collisionality and effective charge at the magnetic axis.
    is_axis = jnp.arange(f_trap.shape[-1]) == 0
    sqrt_f_trap = jnp.where(is_axis, 0.0, jnp.sqrt(jnp.where(is_axis, 1.0, f_trap)))
    return (
        (alpha_0 + 0.7 * Z_eff * sqrt_f_trap * jnp.sqrt(nu_i_star))
        / (1 + 0.18 * jnp.sqrt(nu_i_star))
        - 0.002 * nu_i_star**2 * f_trap**6
    ) / (1 + 0.004 * nu_i_star**2 * f_trap**6)


# TODO: Remove this assignment once TORAX guards Redl's sqrt(f_trap) on axis.
_redl_formulas.calculate_alpha = _calculate_redl_alpha_axis_safe
# TODO: Remove once TORAX's EQDSKData coerces empty xlim/zlim arrays to None.
_eqdsk._enforce_torax_sign_convention = _enforce_sign_empty_limiter_safe
