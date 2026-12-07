# Physics randomization ranges

`PhysicsRandomizationWrapper`, included by `RealisticWrappers`, samples every configured parameter independently and
uniformly for every transition. The sample used to produce `s[t+1]` is stored
in the inner `EnvState.phys_params`; immediately after reset that mapping contains nominal
values. `OracleWrappers` leaves the nominal configuration in place. Explicit
`with_physics` updates persist until overwritten or reset. Declare either an
absolute range or a range relative to the nominal runtime value at `t=0`
(multi-point schedules are scaled proportionally by `value / nominal(t=0)`):

```yaml
physics_randomization:
  pedestal.structure_model.T_e_top: {relative: [0.8, 1.2]}
  neoclassical.bootstrap_current.bootstrap_multiplier: {relative: [0.95, 1.05]}
```

Backend-independent uncertainty for ITER and SPARC lives in their conventional
tokamak base; STEP owns its corresponding common uncertainty in
`tokamaks/step.yaml`. Backend files contain only transport-model uncertainty
(`transport_model.core_transport_models.*`). The loader deep-merges the common
and selected transport ranges for a realistic environment.

`numerics.current_diffusion_time_reduction_factor` is deliberately not randomized.
Registered physical tasks hold it at 1.0; changing it alters the resistive
diffusion timescale and values above one are reserved for explicit unphysical
studies.

`tglfnn_nr` deliberately inherits the same TGLF transport uncertainty as the
linear `tglfnn` backend. It is a solver ablation, not a different stochastic
plant. Thus realistic linear and Newton–Raphson runs sample the same uncertainty
families; `OracleWrappers` omits both common and transport physics
randomization and evaluates the nominal configuration.

## Evidence and interpretation

The TORAX paper identifies turbulent transport, pedestal formation, radiation,
and analytic neoclassical closures as important modelling approximations. The
ranges below are not all statistical confidence intervals. They fall into
three categories, kept distinct here so the configuration is not more certain
than the evidence.

This transition-wise sampling follows the robust/non-stationary MDP framing in
Dulac-Arnold et al. (2019): the transition kernel can change with time within a
trajectory, rather than selecting one stationary perturbed MDP per episode.

| Parameters | Range | Kind | Basis |
|---|---:|---|---|
| `neoclassical.bootstrap_current.bootstrap_multiplier` | 0.95-1.05 x nominal | common fit envelope | Sauter et al. report their bootstrap formulae reproduce numerical Fokker-Planck results to within about 5%. |
| `pedestal.structure_model.T_i_top`, `pedestal.structure_model.T_e_top`, `pedestal.structure_model.n_e_top` | 0.8-1.2 x nominal | validation envelope mapped to inputs | Cross-machine EPED validation reports roughly 20-25% scatter in pedestal predictions. TORAX exposes prescribed pedestal temperatures and density rather than an EPED pressure output, so the envelope is applied independently to those primitives. This is deliberately conservative for pedestal pressure. |
| `pedestal.formation_model.P_LH_prefactor` | 0.8-1.25 x nominal | common propagated fit uncertainty | Martin scaling is `0.0488 exp(+-0.057) n^0.717+-0.035 B^0.803+-0.032 S^0.941+-0.019`. Combining coefficient/exponent extremes at ITER-like values gives approximately 0.81-1.23 x nominal, rounded outward. The adaptive-transport Martin pedestal is shared across conventional backends. |
| QLKNN `collisionality_multiplier` | 0.85-1.15 x nominal | sensitivity proxy | QLKNN reports profile discrepancies of about 1-15% and dynamic errors of about 4-10% against QuaLiKiz/JETTO. Source-defined ITG/ETG nominal corrections stay locked; collisionality is the declared local calibration/randomization proxy. |
| TGLFNN `collisionality_multiplier` | 0.8-1.2 x nominal | sensitivity proxy | Published TGLF validation shows profile errors around 15-26%. TORAX has no global TGLFNN flux multiplier, so collisionality is randomized as a proxy, not claimed as a measured uncertainty on collisionality itself. The range applies equally to realistic `tglfnn` and `tglfnn_nr` runs. |
| CGM stiffness/partition coefficients | 0.9-1.1 x nominal | interim engineering model-form prior | TORAX describes CGM's stiffness and exponent as free coefficients in a deliberately simplified critical-gradient model. No calibrated uncertainty is supplied, so the training prior is capped at +/-10% pending calibration. |
| BgB transport multipliers | 0.9-1.1 x nominal | interim engineering model-form prior | Bohm-GyroBohm is semi-empirical and its coefficients are machine/calibration dependent. No transferable statistical uncertainty is available, so the training prior is capped at +/-10% pending calibration. |
| Fixed inner/outer transport patches | 0.9-1.1 x nominal | interim engineering model-form prior | TORAX adds these patches specifically where the surrogate transport model is not validated (magnetic axis/sawtooth core and outer edge). The training prior is capped at +/-10% pending calibration. |
| Mavrin `radiation_multiplier` | 0.9-1.1 x nominal | interim engineering model-form prior | Radiation is highly sensitive to impurity state and atomic modelling; older cooling-rate datasets differ by as much as a factor of two for some low-Z impurities. The training prior is conservatively capped at +/-10% pending calibration rather than treating that spread as a Mavrin-fit uncertainty. |
| STEP `fraction_P_heating` | 0.9-1.1 x nominal | interim engineering scenario prior | The flat radiation fraction is a scenario calibration rather than a first-principles prediction, so the training prior is capped at +/-10% pending calibration. |
| KSTAR `world_model.ensemble_member` | discrete `{0..9}` (nominal `-1` = ensemble mean) | learned epistemic ensemble | The packaged NeoRL2 KSTAR `fusion_lstm` and `bpw` weights form 10-member neural-network ensembles. Following MBRL ensemble sampling (PETS TS1, Chua et al. 2018; ME-TRPO, Kurutach et al. 2018), each realistic transition samples one ensemble member uniformly while `OracleWrappers` and reset use the 10-member mean. Direct isotropic noise on frozen LSTM/BatchNorm weights is avoided because it breaks recurrent stability and scales poorly under `vmap`. |

Sources:

- Dulac-Arnold et al., [Challenges of Real-World Reinforcement Learning](https://arxiv.org/abs/1904.12901).
- Chua et al., [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](https://arxiv.org/abs/1805.12114).
- Kurutach et al., [Model-Ensemble Trust-Region Policy Optimization](https://arxiv.org/abs/1802.10592).
- Citrin et al., [TORAX: A Fast and Differentiable Tokamak Transport Simulator in JAX](https://arxiv.org/abs/2406.06718).
- Sauter et al., [Neoclassical conductivity and bootstrap current formulas for general axisymmetric equilibria and arbitrary collisionality regime](https://infoscience.epfl.ch/entities/publication/f8bcbda0-d231-42b5-b556-2d3f0ca0b59d).
- van de Plassche et al., [Fast modeling of turbulent transport in fusion plasmas using neural networks](https://arxiv.org/abs/1911.05617).
- Martin et al. scaling as documented by [PROCESS: Plasma H-mode](https://ukaea.github.io/PROCESS/physics-models/plasma_h_mode/).
- Snyder et al., [Cross-machine validation of the EPED model](https://meetings-archive.aps.org/dpp/2015/tp12/90/).
- Rodriguez-Fernandez et al., [Validation of TGLF across a database of MAST, MAST-U and NSTX discharges](https://archive.aps.org/dpp/2024/pp12/97/).
- Post et al., [Steady-state radiative cooling rates for low-density, high-temperature plasmas](https://arxiv.org/abs/plasm-ph/9506001).
