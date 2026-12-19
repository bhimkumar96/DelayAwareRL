"""Train and evaluate one actor on the bounded time-varying input-delay study."""
from __future__ import annotations

import argparse
import json
from itertools import product
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import DDPG, PPO, SAC

from environment import COST_CAP_U, COST_CAP_X
from plant_models import make_plant, make_signal
from rollouts import load_model
from train import DEFAULT_STEPS, TanhMeanPolicy, build
from variable_delay_environment import VariableDelaySwitchedEnv, make_delay_trace

ALGORITHMS = {"SAC": SAC, "PPO": PPO, "DDPG": DDPG}
OBSERVATIONS = ("aware", "buffer", "history")
MODE_FAMILIES = ("periodic", "adt", "arbitrary")
STUDY_DELAY_FAMILIES = ("iid", "bursts", "alternating", "blocks")
DELAY_FAMILIES = (*STUDY_DELAY_FAMILIES, "cyclic")
FAILED_STAGE_COST = COST_CAP_X + COST_CAP_U
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "variable_delay_results"
FIXED_DELAY = 3


def fixed_feature_columns(source_width, n_states, depth, observation):
    """Return pairs of columns for the shared physical observation features."""
    first_command = 2 * n_states
    columns = [(j, j) for j in range(first_command)]
    new_queue_size = 0 if observation == "history" else depth
    if observation != "history":
        columns.extend(
            (first_command + j, first_command + new_queue_size - FIXED_DELAY + j)
            for j in range(FIXED_DELAY)
        )
    columns.extend(
        (j, j + new_queue_size - FIXED_DELAY)
        for j in range(first_command + FIXED_DELAY, source_width)
    )
    return columns


def transplant_network(source, target, columns):
    """Copy one MLP, remapping the input layer and leaving new inputs at zero."""
    old_state, new_state = source.state_dict(), target.state_dict()
    if old_state.keys() != new_state.keys():
        raise ValueError("the fixed and variable-delay actor architectures differ")
    first_weight = next((name for name, value in new_state.items() if value.ndim == 2), None)
    if first_weight is None:
        raise ValueError("the actor has no input weight matrix")
    for name in new_state:
        if name == first_weight:
            mapped = torch.zeros_like(new_state[name])
            if old_state[name].shape[0] != mapped.shape[0]:
                raise ValueError("the fixed and variable-delay actor layer widths differ")
            for old_column, new_column in columns:
                mapped[:, new_column].copy_(old_state[name][:, old_column])
            new_state[name] = mapped
        else:
            if old_state[name].shape != new_state[name].shape:
                raise ValueError(f"the fixed and variable-delay parameters differ for {name}")
            new_state[name] = old_state[name]
    target.load_state_dict(new_state)


def initialise_actor(model, fixed_model, plant, depth, observation):
    columns = fixed_feature_columns(
        fixed_model.observation_space.shape[0], plant.n, depth, observation,
    )
    if isinstance(model, PPO):
        transplant_network(
            fixed_model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.policy_net, columns,
        )
        model.policy.action_net.load_state_dict(fixed_model.policy.action_net.state_dict())
    elif isinstance(model, SAC):
        transplant_network(fixed_model.actor.latent_pi, model.actor.latent_pi, columns)
        model.actor.mu.load_state_dict(fixed_model.actor.mu.state_dict())
        model.actor.log_std.load_state_dict(fixed_model.actor.log_std.state_dict())
    else:
        transplant_network(fixed_model.actor.mu, model.actor.mu, columns)
        model.actor_target.load_state_dict(model.actor.state_dict())


class FrozenFixedActor:
    """Present the fixed-delay checkpoint with the three latest commands."""

    def __init__(self, model, plant, depth):
        self.model = model
        self.num_timesteps = model.num_timesteps
        self.columns = [
            new_column
            for _, new_column in fixed_feature_columns(
                model.observation_space.shape[0], plant.n, depth, "buffer",
            )
        ]

    def predict(self, observation, deterministic=True):
        return self.model.predict(observation[..., self.columns], deterministic=deterministic)


def delay_sensitivity(model, env, observation):
    """Command span when only the announced lag and selected command vary."""
    taps = range(env.d_min, env.d_max + 1)
    count = len(taps)
    batch = np.repeat(observation[None, :], count, axis=0)
    buffer = np.asarray(env.q)
    batch[:, -(count + 1):-1] = np.eye(count, dtype=batch.dtype)
    batch[:, -1] = [buffer[-tap] / env.P.u_span for tap in taps]
    actions, _ = model.predict(batch, deterministic=True)
    commands = env.P.u_star + env.P.u_span * np.clip(actions.reshape(-1), -1.0, 1.0)
    return float(np.ptp(np.clip(commands, env.P.u_min, env.P.u_max)))


def evaluate_episode(model, env, sensitivity_stride):
    observation, _ = env.reset(seed=0)
    applied_delays = []
    issued_commands = [env.P.u_star + env.q[-1]]
    costs = []
    error_inside_band = [np.all(np.abs(env.x - env.P.x_star) <= env.P.band)]
    spans = []
    terminated = False

    for k in range(env.P.N):
        if env.obs_mode == "aware" and sensitivity_stride and k % sensitivity_stride == 0:
            spans.append(delay_sensitivity(model, env, observation))
        action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, truncated, info = env.step(action)
        issued_commands.append(info["issued"])
        applied_delays.append(info["delay"])
        cost = float(info["cost"])
        costs.append(cost if isfinite(cost) else FAILED_STAGE_COST)
        error_inside_band.append(np.all(np.abs(env.x - env.P.x_star) <= env.P.band))
        if terminated or truncated:
            break

    # Charge failure and the unused horizon at the maximum stage cost.
    # Restrict variation and sustained-settling summaries to completed episodes.
    completed = not terminated and len(costs) == env.P.N
    score = sum(costs)
    if not completed:
        score += FAILED_STAGE_COST * (env.P.N - len(costs))
        if costs:
            score += max(FAILED_STAGE_COST - costs[-1], 0.0)
    settling = None
    variation = None
    if completed:
        inside_suffix = np.logical_and.accumulate(error_inside_band[::-1])[::-1]
        sustained = np.flatnonzero(inside_suffix)
        if len(sustained):
            settling = float(sustained[0] * env.P.dt)
        variation = float(np.sum(np.abs(np.diff(issued_commands))))

    return {
        "failed": not completed,
        "steps": len(costs),
        "settling": settling,
        "tv_completed": variation,
        "penalised_cost": float(score),
        "delay_min_seen": min(applied_delays),
        "delay_max_seen": max(applied_delays),
    }, spans


def summarise(episodes, spans):
    settled = [run["settling"] for run in episodes if run["settling"] is not None]
    variations = [run["tv_completed"] for run in episodes if run["tv_completed"] is not None]
    return {
        "episodes": len(episodes),
        "failed": sum(run["failed"] for run in episodes),
        "settled": len(settled),
        "median_settling": float(np.median(settled)) if settled else None,
        "mean_tv_completed": float(np.mean(variations)) if variations else None,
        "mean_penalised_cost": float(np.mean([run["penalised_cost"] for run in episodes])),
        "sensitivity_samples": len(spans),
        "sensitivity_mean": float(np.mean(spans)) if spans else None,
        "sensitivity_p95": float(np.percentile(spans, 95)) if spans else None,
    }


def evaluation_scenario(plant, d_min, d_max, evaluation_seed, mode_family, delay_family, case):
    """Draw a mode signal, delay trace and initial state from independent seeds."""
    seed = np.random.SeedSequence((
        evaluation_seed, MODE_FAMILIES.index(mode_family),
        DELAY_FAMILIES.index(delay_family), case,
    ))
    mode_rng, delay_rng, state_rng = map(np.random.default_rng, seed.spawn(3))
    return (
        make_signal(mode_family, plant, mode_rng),
        make_delay_trace(delay_family, plant.N, d_min, d_max, delay_rng),
        plant.sample_ic(state_rng),
    )


def evaluate(model, args):
    plant = make_plant(args.plant)
    episodes, spans, by_case = [], [], {}
    for mode_family, delay_family in product(MODE_FAMILIES, args.delay_kinds):
        case_episodes, case_spans = [], []
        for case in range(args.episodes_per_case):
            signal, delay_trace, x0 = evaluation_scenario(
                plant, args.d_min, args.d_max, args.evaluation_seed,
                mode_family, delay_family, case,
            )
            env = VariableDelaySwitchedEnv(
                plant, args.d_min, args.d_max, args.observation, randomize=False,
                signal=signal,
                x0=x0,
                q0=np.zeros(args.d_max),
                delay_trace=delay_trace,
            )
            metrics, delay_spans = evaluate_episode(model, env, args.sensitivity_stride)
            metrics.update(mode_family=mode_family, delay_family=delay_family, case=case)
            case_episodes.append(metrics)
            case_spans.extend(delay_spans)
        by_case[f"{mode_family}/{delay_family}"] = summarise(case_episodes, case_spans)
        episodes.extend(case_episodes)
        spans.extend(case_spans)
    return summarise(episodes, spans), by_case, episodes


def run(args):
    name = f"{args.plant}_{args.algorithm.lower()}_{args.observation}_d{args.d_min}-{args.d_max}_s{args.seed}"
    if args.initialise_from_fixed:
        name += "_from_fixed"
    if args.fixed_baseline:
        name += "_fixed_baseline"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / f"{name}.zip"
    start = perf_counter()
    if args.fixed_baseline:
        fixed_model = load_model(args.plant, args.algorithm, "aware", FIXED_DELAY,
                                 args.seed, tag=args.fixed_tag)
        model = FrozenFixedActor(fixed_model, make_plant(args.plant), args.d_max)
    elif args.evaluate_only:
        custom = {"policy_class": TanhMeanPolicy} if args.algorithm == "PPO" else None
        model = ALGORITHMS[args.algorithm].load(checkpoint, device=args.device, custom_objects=custom)
    else:
        def make_training_env(reward_scale):
            return VariableDelaySwitchedEnv(
                args.plant, args.d_min, args.d_max, args.observation, reward_scale=reward_scale,
                reset_profile=args.reset_profile, regulation_bonus=args.regulation_bonus,
            )

        model = build(
            args.algorithm, args.plant, args.d_max, args.observation, args.seed,
            env_factory=make_training_env, device=args.device, learning_rate=args.learning_rate,
        )
        if args.initialise_from_fixed:
            fixed_model = load_model(args.plant, args.algorithm, "aware", FIXED_DELAY,
                                     args.seed, tag=args.fixed_tag)
            initialise_actor(model, fixed_model, make_plant(args.plant), args.d_max, args.observation)
        model.learn(args.steps)
        model.save(checkpoint)
    elapsed = perf_counter() - start

    summary, by_case, episodes = evaluate(model, args)
    experiment = {
        "plant": args.plant,
        "algorithm": args.algorithm,
        "observation": args.observation,
        "delay_bounds": [args.d_min, args.d_max],
        "training_seed": args.seed,
        "evaluation_seed": args.evaluation_seed,
        "steps_seen": model.num_timesteps,
        "initialised_from_fixed": args.initialise_from_fixed,
        "fixed_baseline": args.fixed_baseline,
        "fixed_tag": args.fixed_tag,
        "learning_rate": args.learning_rate,
        "reset_profile": args.reset_profile,
        "regulation_bonus": args.regulation_bonus,
        "checkpoint_seconds": round(elapsed, 2),
        "loaded_checkpoint": args.evaluate_only or args.fixed_baseline,
        "evaluation_delay_families": args.delay_kinds,
        "failure_stage_cost": FAILED_STAGE_COST,
        "sensitivity_stride": args.sensitivity_stride,
        "summary": summary,
        "by_case": by_case,
        "episodes": episodes,
    }
    results = args.output_dir / f"{name}.json"
    results.write_text(json.dumps(experiment, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"results": str(results), **summary}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant", choices=("cstr", "bio"), default="cstr")
    parser.add_argument("--algorithm", type=str.upper, choices=ALGORITHMS, default="PPO")
    parser.add_argument("--observation", choices=OBSERVATIONS, default="aware")
    parser.add_argument("--d-min", type=int, default=2)
    parser.add_argument("--d-max", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, help="Defaults to the corresponding fixed-delay budget.")
    parser.add_argument("--episodes-per-case", type=int, default=5)
    parser.add_argument("--evaluation-seed", type=int, default=91_127)
    parser.add_argument("--delay-kinds", choices=DELAY_FAMILIES, default=STUDY_DELAY_FAMILIES, nargs="+")
    parser.add_argument("--sensitivity-stride", type=int, default=10, help="Use 0 to disable the tap test.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--reset-profile", choices=("broad", "anchored"), default="broad")
    parser.add_argument("--regulation-bonus", type=float, default=0.0,
                        help="Additional training reward when both states are within their bands.")
    parser.add_argument("--fixed-tag", default="", choices=("", "long"),
                        help="Use the longer fixed-delay checkpoint for SAC or DDPG.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evaluate-only", action="store_true", help="Load the checkpoint in output-dir.")
    initialisation = parser.add_mutually_exclusive_group()
    initialisation.add_argument(
        "--initialise-from-fixed", action="store_true",
        help="Warm-start the actor from the matching three-sample CSTR checkpoint.",
    )
    initialisation.add_argument(
        "--fixed-baseline", action="store_true",
        help="Evaluate a frozen three-sample CSTR checkpoint with a three-command observation.",
    )
    args = parser.parse_args()
    if args.steps is None:
        args.steps = DEFAULT_STEPS[args.algorithm]
    if not (1 <= args.d_min < args.d_max):
        parser.error("require 1 <= d-min < d-max")
    if min(args.steps, args.episodes_per_case) < 1:
        parser.error("steps and episodes-per-case must be positive")
    if min(args.seed, args.evaluation_seed, args.sensitivity_stride) < 0:
        parser.error("seeds and sensitivity-stride must be nonnegative")
    if len(set(args.delay_kinds)) != len(args.delay_kinds):
        parser.error("delay-kinds may not repeat")
    if (args.initialise_from_fixed or args.fixed_baseline) and (args.plant != "cstr" or args.d_max < FIXED_DELAY):
        parser.error("fixed-delay checkpoints require the CSTR and d-max >= 3")
    if args.fixed_baseline and (args.observation != "buffer" or args.evaluate_only):
        parser.error("use --observation buffer for the fixed baseline; it loads its own checkpoint")
    if args.fixed_tag and (args.algorithm == "PPO" or
                           not (args.initialise_from_fixed or args.fixed_baseline)):
        parser.error("--fixed-tag long is for a SAC/DDPG fixed checkpoint")
    if args.learning_rate is not None and not (isfinite(args.learning_rate) and args.learning_rate > 0):
        parser.error("learning rate must be finite and positive")
    if not (isfinite(args.regulation_bonus) and args.regulation_bonus >= 0):
        parser.error("regulation bonus must be finite and nonnegative")
    run(args)


if __name__ == "__main__":
    main()
