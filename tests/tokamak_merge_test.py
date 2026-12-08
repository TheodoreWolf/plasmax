"""Tokamak-layer merge: device defaults inherited, scenario deltas override.

A scenario env sets ``tokamak: iter`` and inherits the packaged ITER tokamak
config (geometry plumbing, ion mix, actuators, observations, disruption); it
overlays only its scenario-specific deltas.
"""

from pathlib import Path

import pytest
import yaml

from plasmax.environment import registry
from plasmax.environment.merge import _merge_env_and_backend, load_env_layers

_STEP_ENV = "step/spp_001_ec_hd/flattop"
_STEP_BACKEND = "bohm_gyrobohm_step"


def _merge(env, backend="cgm"):
    return _merge_env_and_backend(env, backend)


class ScenarioLayerMergeTest:
    def test_shared_base_and_phase_overrides_preserve_nested_fields(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fragments: dict[str, dict[str, object]] = {
            "tokamaks/test_device.yaml": {
                "torax": {
                    "time_step_calculator": {"t_final": 1.0, "dt": 0.25},
                    "pedestal": {"T_i_ped": 1.0, "T_e_ped": 2.0},
                },
                "observations": {"realistic": {"resolution": {"T_e": 1, "T_i": 2}}},
            },
            "envs/test_device/test_scenario/base.yaml": {
                "tokamak": "test_device",
                "scenario": "test_scenario",
                "torax": {
                    "time_step_calculator": {"t_final": 2.0},
                    "pedestal": {"T_i_ped": 3.0},
                },
            },
            "envs/test_device/test_scenario/rampup.yaml": {
                "torax": {"time_step_calculator": {"t_final": 3.0}},
                "observations": {"realistic": {"resolution": {"T_e": 3}}},
            },
            "envs/test_device/test_scenario/flattop.yaml": {
                "torax": {"time_step_calculator": {"t_final": 4.0}},
                "observations": {"realistic": {"resolution": {"T_e": 4}}},
            },
            "wrappers.yaml": {
                "observations": {"realistic": {"resolution": {"T_e": 5}}},
            },
        }
        for relative_path, fragment in fragments.items():
            path = tmp_path / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(fragment))
        monkeypatch.setattr(registry, "CONFIGS_DIR", tmp_path)
        monkeypatch.setattr(
            registry,
            "ENV_ALIASES",
            {
                f"test_device/test_scenario/{phase}": (
                    tmp_path / "envs/test_device/test_scenario" / f"{phase}.yaml"
                )
                for phase in ("rampup", "flattop")
            },
        )

        for phase, t_final in (("rampup", 3.0), ("flattop", 4.0)):
            merged = load_env_layers(f"test_device/test_scenario/{phase}")
            # The shared base overrides one device leaf and retains its sibling.
            assert merged["torax"]["pedestal"] == {"T_i_ped": 3.0, "T_e_ped": 2.0}
            # Each phase wins over the base without dropping device defaults.
            assert merged["torax"]["time_step_calculator"] == {
                "t_final": t_final,
                "dt": 0.25,
            }
            # Wrappers apply last, while unrelated nested fields still survive.
            assert merged["observations"]["realistic"]["resolution"] == {
                "T_e": 5,
                "T_i": 2,
            }
            assert merged["tokamak"] == "test_device"
            assert merged["scenario"] == "test_scenario"


class TokamakMergeTest:
    def test_actuator_overrides_and_disruption_inherited_from_tokamak(self):
        # Flat-top experiments widen the NBI ceiling to the transferred 51 MW
        # operating point; other phases retain the 50 MW tokamak default.
        expected_nbi_high = {
            "iter/hybrid/flattop": 51.0e6,
            "iter/baseline/rampup": 50.0e6,
            "iter/advanced/flattop": 51.0e6,
        }
        for env, nbi_high in expected_nbi_high.items():
            m = _merge(env)
            acts = {a["name"]: a for a in m["actuators"]}
            assert acts["P_nbi"]["high"] == nbi_high
            assert acts["rho_eccd"]["low"] == 0.0
            assert m["disruption"]["greenwald_metric"] == "volume_avg"
            assert m["disruption"]["greenwald_threshold"] == 1.0

    def test_scenario_deltas_override_and_survive(self):
        m = _merge("iter/baseline/flattop")
        # Env-set scalars survive the merge.
        assert m["torax"]["plasma_composition"]["Z_eff"] == 1.7
        assert m["torax"]["time_step_calculator"]["t_final"] == 200.0
        assert (
            m["torax"]["geometry"]["geometry_file"]
            == "references/iter_baseline_450s.eqdsk"
        )
        # Device-level torax fields come from the tokamak.
        assert m["torax"]["plasma_composition"]["main_ion"] == {"D": 0.5, "T": 0.5}
        assert m["torax"]["numerics"]["current_diffusion_time_reduction_factor"] == 1
        assert m["torax"]["geometry"]["cocos"] == 7
        # Raw composition retains provenance; final validation strips it.
        assert m["tokamak"] == "iter"

    def test_scenario_base_shared_across_phases_with_phase_overrides(self):
        # base.yaml holds the physics common to a scenario's phases; each phase
        # file overlays only its deltas (I_p schedule, t_final, geometry, ...).
        rampup = _merge("iter/hybrid/rampup")
        flattop = _merge("iter/hybrid/flattop")
        # The physical hot reference keeps the exact upstream pedestal; the
        # constrained cold anchor keeps the upstream ramp-up pedestal.
        assert rampup["torax"]["pedestal"]["structure_model"]["T_i_top"] == 1.0
        assert flattop["torax"]["pedestal"]["structure_model"]["T_i_top"] == 4.5
        for merged in (rampup, flattop):
            assert merged["physics_randomization"]
        # The ramp source is exact upstream. The flat top uses the transferred
        # TORAX-reference vector with all 51 MW in generic NBI heat.
        assert rampup["torax"]["sources"]["generic_heat"]["P_total"] == 20.0e6
        assert flattop["torax"]["sources"]["generic_heat"]["P_total"] == 51.0e6
        rampup_actuators = {item["name"]: item for item in rampup["actuators"]}
        flattop_actuators = {item["name"]: item for item in flattop["actuators"]}
        assert rampup_actuators["P_nbi"]["init"] == 20.0e6
        assert flattop_actuators["P_nbi"]["init"] == 51.0e6
        # Phase deltas differ and win over base.
        assert rampup["torax"]["time_step_calculator"]["t_final"] == 100.0
        assert rampup["torax"]["time_step_calculator"]["dt"] == 0.1
        assert flattop["torax"]["time_step_calculator"]["t_final"] == 440.0
        assert flattop["torax"]["time_step_calculator"]["dt"] == 0.1
        assert isinstance(rampup["torax"]["geometry"]["geometry_file"], dict)
        assert (
            flattop["torax"]["geometry"]["geometry_file"] == "iter_hybrid_ip105.eqdsk"
        )
        # Raw composition retains scenario provenance for the final loader.
        assert rampup["scenario"] == "hybrid"


class RadiationBackendIndependenceTest:
    """Ohmic + brems + Mavrin impurity radiation are tokamak-owned, so every
    transport backend resolves the same source stack (closes the old ITER+BgB
    impurity-radiation omission)."""

    def test_hybrid_control_horizons_identical_across_backends(self):
        for backend in (
            "cgm",
            "qlknn",
            "tglfnn",
            "tglfnn_nr",
            "bohm_gyrobohm",
        ):
            rampup = _merge("iter/hybrid/rampup", backend)["torax"][
                "time_step_calculator"
            ]
            flattop = _merge("iter/hybrid/flattop", backend)["torax"][
                "time_step_calculator"
            ]
            assert (rampup["t_final"], rampup["dt"]) == (100.0, 0.1)
            assert (flattop["t_final"], flattop["dt"]) == (440.0, 0.1)

    def test_iter_source_stack_identical_across_backends(self):
        for backend in (
            "cgm",
            "qlknn",
            "tglfnn",
            "tglfnn_nr",
            "bohm_gyrobohm",
        ):
            src = _merge("iter/hybrid/flattop", backend)["torax"]["sources"]
            assert "ohmic" in src
            assert src["bremsstrahlung"]["use_relativistic_correction"] is True
            assert src["impurity_radiation"]["model_name"] == "mavrin_fit"

    def test_sparc_source_stack_identical_across_backends(self):
        for backend in ("cgm", "bohm_gyrobohm"):
            src = _merge("sparc/prd/flattop", backend)["torax"]["sources"]
            assert "ohmic" in src
            assert src["impurity_radiation"]["model_name"] == "mavrin_fit"

    def test_radiation_multiplier_randomization_tokamak_owned(self):
        # Moved from the surrogate backends to the tokamak layer, so it is
        # present even on bohm_gyrobohm which never declared it.
        for backend in ("cgm", "bohm_gyrobohm"):
            rand = _merge("iter/hybrid/rampdown", backend)["physics_randomization"]
            assert "sources.impurity_radiation.radiation_multiplier" in rand

    def test_step_keeps_lumped_radiation(self):
        # STEP's env-side P_in_scaled_flat_profile lump already includes
        # synchrotron; dropping backend-owned brems removes a double-count.
        src = _merge(_STEP_ENV, _STEP_BACKEND)["torax"]["sources"]
        assert src["impurity_radiation"]["model_name"] == "P_in_scaled_flat_profile"
        assert "bremsstrahlung" not in src
        assert "cyclotron_radiation" not in src


class SawtoothMergeTest:
    """Sawtooth MHD is scenario-owned and statically budgeted."""

    def test_sawtooth_enabled_where_q_crosses_one(self):
        for scenario in (
            "iter/baseline",
            "iter/hybrid",
            "sparc/prd",
            "sparc/reduced_field",
        ):
            for phase in ("rampup", "flattop", "rampdown"):
                merged = _merge(f"{scenario}/{phase}")
                saw = merged["torax"]["mhd"]["sawtooth"]
                assert saw["trigger_model"] == {
                    "model_name": "simple",
                    "s_critical": 0.1,
                    "minimum_radius": 0.05,
                }
                assert saw["redistribution_model"] == {
                    "model_name": "simple",
                    "flattening_factor": 1.01,
                    "mixing_radius_multiplier": 1.1,
                }
                assert saw["crash_step_duration"] == 1.0e-5
                assert merged["stepping"]["max_event_substeps"] == 1

    def test_sawtooth_absent_where_q_stays_above_one(self):
        for phase in ("rampup", "flattop", "rampdown"):
            merged = _merge(f"iter/advanced/{phase}")
            assert "mhd" not in merged["torax"]
            assert "stepping" not in merged
        step = _merge(_STEP_ENV, _STEP_BACKEND)
        assert "mhd" not in step["torax"]
        assert "stepping" not in step

    def test_tglfnn_nr_combines_solver_and_event_budgets(self):
        merged = _merge("iter/hybrid/flattop", "tglfnn_nr")
        assert merged["stepping"] == {
            "max_solver_substeps": 32,
            "max_event_substeps": 1,
        }

    def test_qlknn_proxy_disabled(self):
        # A QLKNN-only input clamp would double-count the physical crash model
        # and make q=1 handling backend-specific.
        transport = _merge("iter/hybrid/flattop", "qlknn")["torax"]["transport"]
        assert transport["core_transport_models"]["qlknn"]["q_sawtooth_proxy"] is False


class SparcMergeTest:
    def test_actuators_and_disruption_inherited_from_tokamak(self):
        # SPARC scenarios inherit the SPARC device interface (ICRF-scaled P_nbi,
        # higher Greenwald threshold) from tokamaks/sparc.yaml.
        for env in ("sparc/prd/rampup", "sparc/reduced_field/flattop"):
            m = _merge(env)
            acts = {a["name"]: a for a in m["actuators"]}
            assert acts["P_nbi"]["high"] == 25.0e6
            assert m["disruption"]["greenwald_threshold"] == 1.1

    def test_reduced_field_uses_its_own_geometry(self):
        m = _merge("sparc/reduced_field/rampup")
        stems = set(m["torax"]["geometry"]["geometry_file"].values())
        assert stems == {
            "sparc_reduced_field_ip010.eqdsk",
            "sparc_reduced_field_ip020.eqdsk",
            "sparc_reduced_field_ip057.eqdsk",
        }
