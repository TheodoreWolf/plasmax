"""PPO training entrypoint, consolidating four previously-separate scripts.

Behaviour is selected by two flags:

* ``--num-seeds N`` (default 1): ``N == 1`` runs a single training job with
  the full rich-plotting wandb callback (``make_training_callback``, Plotly
  figures + poloidal animation). ``N > 1`` vmaps ``N`` independent seeds with
  a single ``jax.vmap(algo.train)`` call and logs cross-seed mean +/- std via
  :class:`training.vmap_logging.SeedBufferLogger` (scalars only —
  per-seed figures can't be meaningfully averaged).
* ``--env.transfer-backend NAME`` (default unset): after training, zero-shot
  evaluate the frozen policy (with its frozen obs-normalisation stats) on a
  second, typically higher-fidelity backend via the shared Envelope collector, logging
  the transfer gap under ``transfer/``. Works with either seed mode.

This subsumes ``train_ppo_wandb.py``, ``train_ppo_vmap.py``,
``train_transfer_ppo.py``, and ``train_transfer_ppo_vmap.py``.

``--env.env_setup`` / ``--env.backend`` / ``--env.transfer_backend`` accept
a ``plasmax.environment.registry`` alias (e.g. ``iter/hybrid/flattop``,
``cgm``) — see ``registry.ENV_ALIASES`` / ``BACKEND_ALIASES``.

Run inside Docker, e.g.:
    uv run python training/train_ppo.py \\
        --env.env_setup iter/hybrid/flattop \\
        --env.backend   cgm

    # multi-seed:
    uv run python training/train_ppo.py --num-seeds 3 ...

    # zero-shot transfer eval after training:
    uv run python training/train_ppo.py --env.transfer-backend qlknn ...
"""

# ruff: noqa: E402

import dataclasses
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from scripts._runtime import set_default_xla_flags

# Disable command-buffer dispatch: vmapping NUM_SEEDS independent runs
# multiplies the number of "alive" CUDA graphs XLA keeps around for
# command-buffer dispatch, which OOMs a 40GB A100 at 3+ seeds on a
# long TORAX scenario. Must be set before importing jax.
set_default_xla_flags("--xla_gpu_enable_command_buffer=")

import jax
import jax.numpy as jnp
import numpy as np
import tyro
import wandb
from envelope import Environment

from agents.ppo import PPOAdapter
from plasmax.environment.factory import make
from plasmax.environment.registry import resolve_backend
from plasmax.wrappers import (
    CorruptedActionWrapper,
    NoiseWrapper,
    ObsDelayWrapper,
    ObsFilterWrapper,
    OracleWrappers,
    PhysicsRandomizationWrapper,
    RealisticWrappers,
)
from scripts.project_paths import wandb_dir
from training.envelope_gymnax import EnvelopeGymnax
from training.evaluation import (
    write_transfer_summary,
)
from training.runs import (
    evaluate_transfer,
    save_run_policies,
    seed_keys,
    validate_seeds,
)
from training.vmap_logging import SeedBufferLogger
from training.wandb_logging import (
    make_buffered_seed_callback,
    make_minimal_training_callback,
    make_training_callback,
    make_world_model_training_callback,
)

# Insertion order matches RealisticWrappers, regardless of CLI token order.
_WRAPPER_FACTORIES: dict[str, Callable[[Environment], Environment]] = {
    "physics": PhysicsRandomizationWrapper,
    "noise": NoiseWrapper,
    "resolution": ObsFilterWrapper.from_resolution_config,
    "filter": ObsFilterWrapper,
    "delay": ObsDelayWrapper,
}

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class EnvConfig:
    env_setup: str = "iter/hybrid/flattop"
    backend: str | None = "bohm_gyrobohm"
    # If set, zero-shot evaluate the trained policy on this second, typically
    # higher-fidelity, backend after training (must share env_setup, and
    # therefore obs/action spaces, with `backend`). Registry alias.
    transfer_backend: str | None = None
    reward: str | None = None
    # Preset (oracle/realistic) or slash-separated wrapper aliases, applied in
    # fixed order: physics/noise/resolution/filter/delay.
    variant: str = "realistic"
    # Number of episodes per training evaluation.
    eval_n_envs: int = 128
    # Fixed evaluation seed, independent of the training RNG.
    eval_seed: int = 0
    # Evaluate the distribution mode rather than sampling policy actions.
    deterministic_eval: bool = False
    dt: float = 0.1  # must match the env YAML's numerics.fixed_dt
    # Force the returns-only eval callback even for a TORAX backend (auto-on for
    # world-model envs, and always used when num_seeds > 1). Skips the
    # physics/geometry logging graph.
    force_minimal_callback: bool = False
    # Append the environment time coordinate as an extra observation scalar.
    time_aware: bool = False
    # Discretize every actuator into this many evenly spaced bins (MultiDiscrete
    # action space; realistic variant only). None = continuous actions.
    quantize_bins: int | None = None
    # Gaussian action-noise std as a fraction of each actuator's range.
    action_noise_scale: float | None = None
    # Number of episodes to roll out per seed during the transfer evaluation.
    transfer_n_envs: int = 128


@dataclasses.dataclass
class PPOConfig:
    total_timesteps: int = 10_000_000
    num_envs: int = 1024
    num_steps: int = 100
    num_epochs: int = 4
    num_minibatches: int = 4
    eval_freq: int = 1_000_000
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    normalize_rewards: bool = False
    normalize_observations: bool = False
    hidden_sizes: tuple[int, ...] = (64, 64)
    activation: str = "swish"


@dataclasses.dataclass
class WandbConfig:
    group: str = "debug"
    project: str = "plasmax"
    entity: str = "flair"
    mode: Literal["online", "offline"] = "online"
    tags: tuple[str, ...] = ()


@dataclasses.dataclass
class Config:
    env: EnvConfig = dataclasses.field(default_factory=EnvConfig)
    ppo: PPOConfig = dataclasses.field(default_factory=PPOConfig)
    wandb: WandbConfig = dataclasses.field(default_factory=WandbConfig)
    seed: int = 0  # first numeric PRNG seed; vmapped runs use consecutive IDs
    num_seeds: int = 1  # >1 vmaps that many independent training runs
    algorithm: Literal["ppo"] = "ppo"
    study: str = "debug"
    # Optional dir to dump per-seed metric history as an .npz (numpy only,
    # num_seeds > 1 only).
    history_dir: str | None = None
    # Optional display name and policy destination; default: outputs/policies.
    run_name: str | None = None
    checkpoint_dir: str | None = None
    # Save inference policies and upload them as a W&B model artifact.
    save_policy: bool = True
    # Also save the policy at every evaluation, including the initial one.
    # Single-seed only.
    save_eval_policies: bool = False


def _fmt_steps(n: int) -> str:
    """Format timesteps as compact scientific notation, e.g. 500_000 -> '5e5'."""
    s = f"{n:.0e}"
    mantissa, exp = s.split("e")
    return f"{mantissa}e{int(exp)}"


def _stem(alias_or_path: str | None, resolve) -> str:
    """Short label for a registry alias, e.g. 'cgm'."""
    if alias_or_path is None:
        return "native"
    return Path(resolve(alias_or_path)).stem


def _env_label(alias_or_path: str) -> str:
    """Run-name label for an env: its address with '/' flattened to '_', e.g.
    'iter/hybrid/flattop' -> 'iter_hybrid_flattop'."""
    return alias_or_path.replace("/", "_")


def _backend_kind(alias_or_path: str) -> str:
    return "world_model" if alias_or_path == "kstar_worldmodel" else "torax"


def _run_name(cfg: Config) -> str:
    env_name = _env_label(cfg.env.env_setup)
    backend_name = _stem(cfg.env.backend, resolve_backend)
    is_world_model = _backend_kind(cfg.env.env_setup) == "world_model"
    reward_name = cfg.env.reward or "task"

    if cfg.env.transfer_backend is not None:
        transfer_backend_name = _stem(cfg.env.transfer_backend, resolve_backend)
        name = (
            f"{env_name}-{backend_name}2{transfer_backend_name}-{cfg.env.variant}"
            f"-{_fmt_steps(cfg.ppo.total_timesteps)}-{reward_name}"
        )
    else:
        name = f"{env_name}-{backend_name}-{_fmt_steps(cfg.ppo.total_timesteps)}"
        if is_world_model:
            name += f"-{cfg.env.variant}"
        else:
            name += f"-{cfg.env.variant}-{reward_name}"

    if cfg.env.time_aware:
        name += "-time_aware"
    if cfg.env.quantize_bins is not None:
        name += f"-q{cfg.env.quantize_bins}"
    if cfg.env.action_noise_scale is not None:
        name += f"-action_noise{cfg.env.action_noise_scale:g}"
    if cfg.env.deterministic_eval:
        name += "-det_eval"
    if cfg.num_seeds > 1:
        name += f"-{cfg.num_seeds}seeds"
    return name


def _timed(label: str, fn):
    """Prints ``label``, runs ``fn()``, prints elapsed; returns (result, seconds)."""
    print(f"{label}...", flush=True)
    t0 = time.monotonic()
    result = fn()
    dt = time.monotonic() - t0
    print(f"{label} done in {dt:.3f}s", flush=True)
    return result, dt


def _print_transfer_metrics(metrics: dict[str, float | str]) -> None:
    print(
        f"Transfer {metrics['transfer/source_backend']} -> "
        f"{metrics['transfer/target_backend']}: "
        f"source return {metrics['transfer/source_return_mean']:.3f}, "
        f"target return {metrics['transfer/target_return_mean']:.3f} "
        f"(ratio {metrics['transfer/return_ratio']:.3f})",
        flush=True,
    )


def _build_algo(cfg: Config, env):
    gymnax_env = EnvelopeGymnax(env)
    return PPOAdapter.create(
        env=gymnax_env,
        env_params=gymnax_env.default_params,
        total_timesteps=cfg.ppo.total_timesteps,
        num_envs=cfg.ppo.num_envs,
        num_steps=cfg.ppo.num_steps,
        num_epochs=cfg.ppo.num_epochs,
        num_minibatches=cfg.ppo.num_minibatches,
        eval_freq=cfg.ppo.eval_freq,
        learning_rate=cfg.ppo.learning_rate,
        gamma=cfg.ppo.gamma,
        gae_lambda=cfg.ppo.gae_lambda,
        clip_eps=cfg.ppo.clip_eps,
        vf_coef=cfg.ppo.vf_coef,
        ent_coef=cfg.ppo.ent_coef,
        max_grad_norm=cfg.ppo.max_grad_norm,
        normalize_rewards=cfg.ppo.normalize_rewards,
        normalize_observations=cfg.ppo.normalize_observations,
        agent_kwargs={
            "hidden_layer_sizes": cfg.ppo.hidden_sizes,
            "activation": cfg.ppo.activation,
        },
    )


def _load_env(cfg: Config, backend_alias_or_path: str | None) -> Environment:
    variant = cfg.env.variant
    selected = set() if variant in ("oracle", "realistic") else set(variant.split("/"))
    unknown = selected - _WRAPPER_FACTORIES.keys()
    if unknown:
        raise ValueError(
            f"Unknown wrapper aliases {sorted(unknown)}. "
            f"Valid choices: {', '.join(_WRAPPER_FACTORIES)}; "
            "whole-value presets: oracle, realistic"
        )
    if cfg.env.quantize_bins is not None and variant != "realistic":
        raise ValueError("quantize_bins is a realistic action degradation")

    # make resolves registry aliases for both env_setup and backend
    # internally (plasmax.environment.registry.resolve_env/resolve_backend).
    env = make(
        cfg.env.env_setup,
        backend_alias_or_path,
        reward=cfg.env.reward,
    )
    if cfg.env.action_noise_scale is not None:
        env = CorruptedActionWrapper(env, noise_scale=cfg.env.action_noise_scale)
    if variant == "realistic":
        return RealisticWrappers(
            env, time_aware=cfg.env.time_aware, quantize_bins=cfg.env.quantize_bins
        )
    for alias, wrapper in _WRAPPER_FACTORIES.items():
        if alias in selected:
            env = wrapper(env)
    return OracleWrappers(env, time_aware=cfg.env.time_aware)


# ---------------------------------------------------------------------------
# Single-seed training (num_seeds == 1)
# ---------------------------------------------------------------------------


def _train_single(cfg: Config, env, algo):
    del env
    episode_steps = algo.env_params.max_steps_in_episode
    evaluator_options = {
        "eval_rng": jax.random.PRNGKey(cfg.env.eval_seed),
        "deterministic": cfg.env.deterministic_eval,
    }

    if cfg.env.force_minimal_callback:
        eval_cb = make_minimal_training_callback(
            num_steps=episode_steps,
            n_seeds=cfg.env.eval_n_envs,
            **evaluator_options,
        )
    elif _backend_kind(cfg.env.env_setup) == "world_model":
        eval_cb = make_world_model_training_callback(
            num_steps=episode_steps,
            n_seeds=cfg.env.eval_n_envs,
            **evaluator_options,
        )
    else:
        eval_cb = make_training_callback(
            num_steps=episode_steps,
            n_seeds=cfg.env.eval_n_envs,
            dt=cfg.env.dt,
            **evaluator_options,
        )
    if cfg.save_eval_policies:
        eval_cb = _with_policy_snapshot(eval_cb)
    algo = algo.with_eval_callback(eval_cb)

    rng = jax.random.PRNGKey(cfg.seed)
    train_fn = jax.jit(algo.train)

    lowered, t_lower = _timed("Lowering", lambda: train_fn.lower(rng))
    _, t_compile = _timed("Compiling", lowered.compile)  # warms the jit cache
    wandb.log({"time/lower_s": t_lower, "time/compile_s": t_compile}, step=0)

    # Call the jitted function directly (reusing the compilation warmed above)
    # rather than the Lowered.compile() executable: the latter's Compiled.__call__
    # trips a const-arg mismatch on JAX 0.10.x ("compiled for N inputs but called
    # with 1") because algo.train closes over many constant arrays.
    def _run():
        ts, results = train_fn(rng)
        jax.block_until_ready((ts, results))
        jax.effects_barrier()
        return ts, results

    (ts, results), t_train = _timed("Training", _run)
    metrics = {"time/train_s": t_train, "run/actual_train_steps": int(ts.global_step)}
    wandb.log(metrics)
    return ts, results, metrics


def _with_policy_snapshot(callback):
    """Also return the inference state; Rejax stacks it like the evaluation."""

    def wrapped(algo, ts, rng, train_metrics):
        snapshot = (ts.actor_ts.params, ts.obs_rms_state, ts.global_step)
        return callback(algo, ts, rng, train_metrics), snapshot

    return wrapped


def _save_eval_policies(algo, ts, results, snapshots, cfg, run_name):
    """Export the policy at every evaluation in the final policy's format."""
    params, obs_rms_state, steps = snapshots
    paths = ()
    for i in range(len(steps)):
        actor_params, rms, evaluation = jax.tree.map(
            lambda x, i=i: x[i], (params, obs_rms_state, results)
        )
        state = ts.replace(
            actor_ts=ts.actor_ts.replace(params=actor_params),
            obs_rms_state=rms,
            global_step=steps[i],
        )
        paths += save_run_policies(
            algo,
            state,
            cfg,
            f"{run_name}-eval{i:02d}",
            batched=False,
            results=evaluation,
            metrics={"parent_run_name": run_name, "eval_index": i},
        )
    return paths


def _run_single(cfg: Config, run_name: str) -> None:
    wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        dir=wandb_dir(),
        name=run_name,
        group=cfg.wandb.group,
        mode=cfg.wandb.mode,
        config=dataclasses.asdict(cfg),
        tags=list(cfg.wandb.tags),
        job_type=cfg.algorithm,
    )

    env = _load_env(cfg, cfg.env.backend)
    algo = _build_algo(cfg, env)

    ts, results, metrics = _train_single(cfg, env, algo)
    if cfg.save_eval_policies:
        results, snapshots = results
    if cfg.save_policy:
        paths = save_run_policies(
            algo,
            ts,
            cfg,
            run_name,
            batched=False,
            results=results,
            metrics=metrics,
        )
        if cfg.save_eval_policies:
            paths += _save_eval_policies(algo, ts, results, snapshots, cfg, run_name)
        artifact = wandb.Artifact(run_name, type="model")
        for path in paths:
            artifact.add_file(str(path))
            print(f"Saved policy to {path}", flush=True)
        wandb.log_artifact(artifact)

    if cfg.env.transfer_backend is not None:
        transfer_summary = evaluate_transfer(
            algo,
            ts,
            env,
            _load_env(cfg, cfg.env.transfer_backend),
            cfg,
            batched=False,
        )
        _print_transfer_metrics(transfer_summary)
        wandb.log(transfer_summary)
        summary_path = write_transfer_summary(
            cfg.history_dir,
            run_name,
            transfer_summary,
        )
        if summary_path is not None:
            print(f"Saved transfer summary to {summary_path}", flush=True)

    wandb.finish()
    print("Done.")


# ---------------------------------------------------------------------------
# Multi-seed training (num_seeds > 1), vmapped
# ---------------------------------------------------------------------------


def _run_vmap(cfg: Config, run_name: str) -> None:
    logger = SeedBufferLogger(
        num_seeds=cfg.num_seeds,
        run_name=run_name,
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        group=cfg.wandb.group,
        mode=cfg.wandb.mode,
        config=dataclasses.asdict(cfg),
        out_dir=cfg.history_dir,
        seed_ids=tuple(range(cfg.seed, cfg.seed + cfg.num_seeds)),
        job_type=cfg.algorithm,
        tags=cfg.wandb.tags,
    )

    env = _load_env(cfg, cfg.env.backend)
    algo = _build_algo(cfg, env)
    episode_steps = algo.env_params.max_steps_in_episode

    # World-model envs carry no TORAX postout; log returns-only.
    is_world_model = _backend_kind(cfg.env.env_setup) == "world_model"
    kind = (
        "minimal" if (is_world_model or cfg.env.force_minimal_callback) else "physics"
    )
    for_run = make_buffered_seed_callback(
        logger,
        num_steps=episode_steps,
        n_seeds=cfg.env.eval_n_envs,
        kind=kind,
        # Returns-only TORAX evaluation still benefits from stripping emitted
        # SimState fields that no scalar metric reads. World-model states do
        # not support TORAX's lean-state projection.
        lean=not is_world_model,
        eval_rng=jax.random.PRNGKey(cfg.env.eval_seed),
        deterministic=cfg.env.deterministic_eval,
    )

    def train_one(rng, run_idx):
        # Rebuild the callback inside the trace so each vmapped seed's run_idx
        # tracer flows through to logger.log via jax.debug.callback.
        algo_i = algo.with_eval_callback(for_run(run_idx))
        return algo_i.train(rng)

    seeds = seed_keys(cfg.seed, cfg.num_seeds)
    run_idxs = jnp.arange(cfg.num_seeds)
    train_fn = jax.jit(jax.vmap(train_one))

    lowered, t_lower = _timed(
        f"Lowering ({cfg.num_seeds} seeds)", lambda: train_fn.lower(seeds, run_idxs)
    )
    _, t_compile = _timed("Compiling", lowered.compile)

    logger.start_time = time.time()

    def _run():
        ts, results = train_fn(seeds, run_idxs)
        jax.block_until_ready((ts, results))
        jax.effects_barrier()
        return ts, results

    (ts, results), t_train = _timed("Training", _run)

    log_once = {
        "time/lower_s": t_lower,
        "time/compile_s": t_compile,
        "time/train_s": t_train,
        "run/actual_train_steps": int(np.asarray(ts.global_step[0])),
    }

    if cfg.env.transfer_backend is not None:
        transfer_summary = evaluate_transfer(
            algo,
            ts,
            env,
            _load_env(cfg, cfg.env.transfer_backend),
            cfg,
            batched=True,
        )
        log_once.update(transfer_summary)
        write_transfer_summary(cfg.history_dir, run_name, transfer_summary)

    if cfg.save_policy:
        checkpoints = save_run_policies(
            algo,
            ts,
            cfg,
            run_name,
            batched=True,
            results=results,
            metrics=log_once,
        )
        if checkpoints:
            artifact = wandb.Artifact(run_name, type="model")
            for checkpoint in checkpoints:
                artifact.add_file(str(checkpoint))
                print(f"Saved checkpoint to {checkpoint}", flush=True)
            logger.log_artifact(artifact)

    logger.log_once(log_once)
    logger.finish()
    print("Done.")


def main(cfg: Config) -> None:
    validate_seeds(cfg.env.backend, cfg.num_seeds)
    if cfg.save_eval_policies and (cfg.num_seeds > 1 or not cfg.save_policy):
        raise ValueError("save_eval_policies requires num_seeds=1 and save_policy")
    run_name = cfg.run_name or _run_name(cfg)
    if cfg.num_seeds > 1:
        _run_vmap(cfg, run_name)
    else:
        _run_single(cfg, run_name)


if __name__ == "__main__":
    main(tyro.cli(Config))
