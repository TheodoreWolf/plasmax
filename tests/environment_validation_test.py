"""Construction-time validation for actuator and randomization contracts."""

import jax
import jax.numpy as jnp
import pytest
from helpers import make_default_step_fn, make_test_env

from plasmax.environment.schema import PhysicsRandomizationSpec
from plasmax.environment.validation import (
    validate_actuator_specs,
    validate_physics_randomization,
)
from plasmax.spaces import ActuatorSpec
from plasmax.wrappers import PhysicsRandomizationWrapper, unwrap_to_env_state


def _provider(extra_config=None):
    return make_default_step_fn(extra_config).runtime_params_provider


def _spec(name: str) -> ActuatorSpec:
    return ActuatorSpec(name=name, low=0.0, high=1e7)


class ValidateActuatorSpecsTest:
    @classmethod
    def setup_class(cls):
        cls._provider = _provider()

    @pytest.mark.parametrize("name", ["Ip_A", "v_loop_lcfs_V"])
    def test_boundary_conditions_are_not_actuators(self, name):
        with pytest.raises(ValueError, match="Unknown actuator"):
            validate_actuator_specs([_spec(name)], self._provider)

    def test_source_not_configured_raises(self):
        # ecrh is absent from the default config.
        with pytest.raises(ValueError, match="not configured"):
            validate_actuator_specs([_spec("P_eccd")], self._provider)

    def test_configured_source_passes(self):
        provider = _provider(
            extra_config={
                "sources": {
                    "ecrh": {
                        "P_total": 5e6,
                        "gaussian_location": 0.3,
                        "gaussian_width": 0.1,
                    }
                }
            }
        )
        validate_actuator_specs([_spec("P_eccd")], provider)  # no raise


class ValidatePhysicsRandomizationTest:
    @classmethod
    def setup_class(cls):
        cls._provider = _provider()

    def test_unknown_path_raises(self):
        with pytest.raises(ValueError, match="not configured"):
            validate_physics_randomization(
                {
                    "numerics.not_a_real_param": PhysicsRandomizationSpec(
                        absolute=(0.1, 0.2)
                    )
                },
                self._provider,
            )

    def test_bad_range_raises(self):
        with pytest.raises(ValueError, match="low < high"):
            validate_physics_randomization(
                {
                    "numerics.current_diffusion_time_reduction_factor": (
                        PhysicsRandomizationSpec(absolute=(1.0, 0.5))
                    )
                },
                self._provider,
            )

    def test_scalar_randomization_survives_environment_step(self):
        path = "numerics.current_diffusion_time_reduction_factor"
        env = PhysicsRandomizationWrapper(
            make_test_env(
                physics_randomization={
                    path: PhysicsRandomizationSpec(absolute=(0.5, 1.5))
                }
            )
        )
        state, _ = env.init(jax.random.key(0))
        action = jnp.asarray((env.action_space.low + env.action_space.high) / 2)
        next_state, info = env.step(state, action)
        np_value = unwrap_to_env_state(next_state).phys_params[path]
        assert 0.5 <= float(np_value) <= 1.5
        assert not bool(info.terminated)
        assert not bool(info.truncated)

    def test_spatially_uniform_2d_randomization_survives_environment_step(self):
        path = "transport_model.core_transport_models.prescribed.chi_i"
        from helpers import make_test_config

        cfg = make_test_config(
            transport={
                "core_transport_models": {
                    "prescribed": {
                        "model_name": "prescribed",
                        "chi_i": 1.0,
                        "chi_e": 1.0,
                        "D_e": 0.1,
                        "V_e": 0.0,
                    }
                }
            }
        )
        env = PhysicsRandomizationWrapper(
            make_test_env(
                config=cfg,
                physics_randomization={
                    path: PhysicsRandomizationSpec(relative=(0.9, 1.1))
                },
            )
        )
        state, _ = env.init(jax.random.key(0))
        action = jnp.asarray((env.action_space.low + env.action_space.high) / 2)
        next_state, info = env.step(state, action)
        np_value = unwrap_to_env_state(next_state).phys_params[path]
        assert 0.9 <= float(np_value) <= 1.1
        assert not bool(info.terminated)
        assert not bool(info.truncated)

    def test_static_float_path_passes(self):
        validate_physics_randomization(
            {
                "neoclassical.bootstrap_current.bootstrap_multiplier": (
                    PhysicsRandomizationSpec(absolute=(0.5, 1.5))
                )
            },
            self._provider,
        )

    def test_array_randomization_rejected_at_construction(self):
        with pytest.raises(ValueError, match="spatially varying TimeVaryingArray"):
            make_test_env(
                physics_randomization={
                    "profile_conditions.T_e": PhysicsRandomizationSpec(
                        absolute=(1.0, 2.0)
                    )
                }
            )

    def test_discrete_choices_rejected_on_torax(self):
        with pytest.raises(ValueError, match="continuous absolute or relative"):
            validate_physics_randomization(
                {
                    "numerics.current_diffusion_time_reduction_factor": (
                        PhysicsRandomizationSpec(choices=(0, 1, 2))
                    )
                },
                self._provider,
            )

    def test_time_varying_schedule_with_zero_t0_rejected(self):
        provider = _provider(
            extra_config={
                "sources": {
                    "generic_heat": {
                        "P_total": {0.0: 0.0, 10.0: 5e6},
                        "gaussian_location": 0.0,
                        "gaussian_width": 0.25,
                    }
                }
            }
        )
        with pytest.raises(ValueError, match="zero t=0 nominal"):
            validate_physics_randomization(
                {
                    "sources.generic_heat.P_total": PhysicsRandomizationSpec(
                        relative=(0.8, 1.2)
                    )
                },
                provider,
            )
