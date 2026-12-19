"""Train and evaluate mode-history actors on the variable-delay process suite."""

import argparse
import csv
import gzip
import hashlib
import json
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import numpy as np

from centred_actor import POLICIES
from environment import COST_CAP_U, COST_CAP_X
from mode_history import CURRENT_OBSERVATION, HISTORY_LENGTH, OBSERVATIONS, ModeHistoryEnv
from plant_models import make_plant
from rollouts import metrics
from train import build
from variable_delay_study import ALGORITHMS, MODE_FAMILIES, STUDY_DELAY_FAMILIES, evaluation_scenario


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "mode_history_results"
STUDY_SEED = 381_213
DELAY_BOUNDS = {"cstr": (2, 3), "bio": (4, 5)}
TRAINING_STEPS = {"PPO": 262_144, "SAC": 24_000, "DDPG": 24_000}
STUDY_SEEDS = {"SAC": (1,), "PPO": (1, 2), "DDPG": (1,)}
FAILED_SAMPLE_COST = COST_CAP_X + COST_CAP_U
SCENARIO_COLUMNS = ("plant", "algorithm", "observation", "seed", "mode_family", "delay_family", "case")
TRAJECTORY_COLUMNS = (
    "sample", "time", "next_time", "time_unit", "mode",
    *(f"mode_lag_{lag}" for lag in range(1, HISTORY_LENGTH + 1)),
    "delay_samples", "delay_time", "applied_issue_sample", "applied_issue_mode",
    "state_1", "state_2", "next_state_1", "next_state_2",
    "issued_input", "applied_input", "stage_cost", "inside_band_next", "state_violation",
)


def checkpoint_name(algorithm, observation, seed, d_min, d_max):
    return f"{algorithm.lower()}_{observation}_s{seed}_d{d_min}-{d_max}"


def results_directory(plant, root=RESULTS):
    return root if plant == "cstr" else root / "bioreactor"


def checkpoint_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def command_at_issuance_probe(model, env, action):
    """Sensitivity to the single mode label at the age of the applied command."""
    age = env.delay
    if env.observation in ("delay", CURRENT_OBSERVATION) or age > HISTORY_LENGTH:
        return 0.0
    history = list(env.mode_history())
    encoded = []
    for mode in env.modes:
        if mode != history[age - 1]:
            changed = history.copy()
            changed[age - 1] = mode
            encoded.append(env.observe(env.scaled_state(), env.mode, changed, age))
    if not encoded:
        return 0.0
    alternatives, _ = model.predict(np.asarray(encoded), deterministic=True)
    original = env.P.clip_u(env.P.u_star + env.P.u_span * action)
    commands = np.clip(env.P.u_star + env.P.u_span * alternatives, env.P.u_min, env.P.u_max)
    return float(np.max(np.abs(commands - original)))


def rollout(model, env, probe_stride=0, record_augmented=False):
    observation, _ = env.reset(seed=0)
    plant = env.P
    states = [env.x.copy()]
    issued = [plant.u_star + env.q[-1]]
    applied = []
    modes, ages, histories = [], [], []
    costs = []
    probe = []
    augmented = [env.scaled_state()] if record_augmented else None
    terminated = False
    for k in range(plant.N):
        modes.append(env.mode)
        ages.append(env.delay)
        histories.append(env.mode_history())
        prediction, _ = model.predict(observation, deterministic=True)
        action = float(prediction[0])
        if probe_stride and k >= HISTORY_LENGTH and k % probe_stride == 0:
            probe.append(command_at_issuance_probe(model, env, action))
        observation, _, terminated, truncated, info = env.step([action])
        states.append(env.x.copy())
        if record_augmented:
            augmented.append(env.scaled_state())
        issued.append(info["issued"])
        applied.append(info["applied"])
        cost = info["cost"]
        costs.append(float(cost) if np.isfinite(cost) else FAILED_SAMPLE_COST)
        if terminated or truncated:
            break
    failed = terminated or len(costs) != plant.N
    cost = sum(costs)
    if failed:
        cost += FAILED_SAMPLE_COST * (plant.N - len(costs))
        cost += max(FAILED_SAMPLE_COST - costs[-1], 0.0)
    return {
        "t": np.arange(len(states)) * plant.dt,
        "x": np.asarray(states),
        "u": np.asarray(issued),
        "applied": np.asarray(applied),
        "mode": np.asarray(modes),
        "delay": np.asarray(ages),
        "history": np.asarray(histories),
        "stage_cost": np.asarray(costs),
        "failed": failed,
        "cost": cost,
        "probe": probe,
        "augmented": None if augmented is None else np.asarray(augmented),
    }


def trajectory_rows(trajectory, plant):
    """Log the state and commands on each completed control interval."""
    for k, age in enumerate(trajectory["delay"]):
        age = int(age)
        history = trajectory["history"][k]
        issue_sample = k - age
        if age <= HISTORY_LENGTH:
            issue_mode = int(history[age - 1])
        elif issue_sample >= 0:
            issue_mode = int(trajectory["mode"][issue_sample])
        else:
            issue_mode = None
        x, x_next = trajectory["x"][k:k + 2]
        yield dict(
            sample=k, time=trajectory["t"][k], next_time=trajectory["t"][k + 1],
            time_unit=plant.time_unit, mode=int(trajectory["mode"][k]),
            **{f"mode_lag_{lag}": int(mode) for lag, mode in enumerate(history, start=1)},
            delay_samples=age, delay_time=age * plant.dt,
            applied_issue_sample=issue_sample, applied_issue_mode=issue_mode,
            state_1=x[0], state_2=x[1], next_state_1=x_next[0], next_state_2=x_next[1],
            issued_input=trajectory["u"][k + 1], applied_input=trajectory["applied"][k],
            stage_cost=trajectory["stage_cost"][k],
            inside_band_next=bool(np.all(np.abs(x_next - plant.x_star) <= plant.band)),
            state_violation=not plant.admissible(x_next),
        )


def evaluate(model, plant, args, writer=None, *, probe_stride=10):
    episodes = []
    for mode_family, delay_family in product(MODE_FAMILIES, STUDY_DELAY_FAMILIES):
        for case in range(args.episodes_per_case):
            signal, ages, x0 = evaluation_scenario(
                plant, args.d_min, args.d_max, args.evaluation_seed, mode_family, delay_family, case,
            )
            env = ModeHistoryEnv(
                plant, args.d_min, args.d_max, args.observation, randomize=False,
                signal=signal, x0=x0, q0=np.zeros(args.d_max), delay_trace=ages,
            )
            trajectory = rollout(model, env, probe_stride=probe_stride)
            if writer is not None:
                scenario = dict(
                    plant=plant.name, algorithm=args.algorithm, observation=args.observation,
                    seed=args.seed, mode_family=mode_family, delay_family=delay_family, case=case,
                )
                writer.writerows({**scenario, **step} for step in trajectory_rows(trajectory, plant))
            row = metrics(trajectory, plant)
            inside = np.all(np.abs(trajectory["x"][1:] - plant.x_star) <= plant.band, axis=1)
            row.update(
                mode_family=mode_family, delay_family=delay_family, case=case,
                band_fraction=float(np.sum(inside) / plant.N),
                probe_sum=sum(trajectory["probe"]), probe_count=len(trajectory["probe"]),
                initial_state_1=float(x0[0]), initial_state_2=float(x0[1]),
                applied_tv=float(np.sum(np.abs(np.diff(trajectory["applied"])))),
                samples=len(trajectory["applied"]),
            )
            episodes.append(row)
    return episodes


def summarise(episodes, plant):
    times = [r["settling"] for r in episodes if r["settling"] is not None]
    sizes = sum(r["probe_count"] for r in episodes)
    variations = [r["tv"] for r in episodes if not r["failed"]]
    applied_variations = [r["applied_tv"] for r in episodes if not r["failed"] and r.get("applied_tv") is not None]
    return {
        "runs": len(episodes),
        "failed": sum(r["failed"] for r in episodes),
        "mean_cost": float(np.mean([r["cost"] for r in episodes])),
        "mean_band_fraction": float(np.mean([r["band_fraction"] for r in episodes])),
        "settled": len(times),
        "median_settling": float(np.median(times)) if times else None,
        "settled_by_last_10_steps": sum(
            t <= plant.horizon - 10 * plant.dt + 1e-8 for t in times
        ),
        "mean_tv_completed": float(np.mean(variations)) if variations else None,
        "mean_applied_tv_completed": float(np.mean(applied_variations)) if applied_variations else None,
        "issuance_mode_sensitivity": sum(r["probe_sum"] for r in episodes) / sizes if sizes else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant", choices=DELAY_BOUNDS, default="cstr")
    parser.add_argument("--algorithm", type=str.upper, choices=ALGORITHMS, default="PPO")
    parser.add_argument("--observation", choices=(*OBSERVATIONS, CURRENT_OBSERVATION), default="aligned")
    parser.add_argument("--d-min", type=int)
    parser.add_argument("--d-max", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--evaluation-seed", type=int, default=STUDY_SEED)
    parser.add_argument("--episodes-per-case", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--trajectories", action="store_true",
                        help="Save a compressed CSV of the state, mode history and both commands at each test step.")
    args = parser.parse_args(argv)
    d_min, d_max = DELAY_BOUNDS[args.plant]
    args.d_min = d_min if args.d_min is None else args.d_min
    args.d_max = d_max if args.d_max is None else args.d_max
    output = args.output or results_directory(args.plant)
    plant = make_plant(args.plant)
    steps = TRAINING_STEPS[args.algorithm] if args.steps is None else args.steps
    if not 1 <= args.d_min < args.d_max or min(steps, args.episodes_per_case) < 1:
        parser.error("Require 1 <= d-min < d-max and positive steps and episode count.")
    if min(args.seed, args.evaluation_seed) < 0:
        parser.error("Seeds must be nonnegative.")

    def training_env(reward_scale):
        return ModeHistoryEnv(
            plant, args.d_min, args.d_max, args.observation, reward_scale=reward_scale,
            reset_profile="anchored", regulation_bonus=0.5,
        )

    name = checkpoint_name(args.algorithm, args.observation, args.seed, args.d_min, args.d_max)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f"{name}.zip"
    if args.evaluate_only:
        model = ALGORITHMS[args.algorithm].load(checkpoint, device=args.device)
    else:
        conventional = args.observation == CURRENT_OBSERVATION
        policy = "MlpPolicy" if conventional else POLICIES[args.algorithm]
        options = {} if conventional else {"physical_width": training_env(1.0).physical_width}
        model = build(
            args.algorithm, args.plant, args.d_max, args.observation, args.seed,
            env_factory=training_env, device=args.device, policy=policy, policy_options=options,
        )
        model.learn(total_timesteps=steps)
        model.save(checkpoint)
    trace_path = output / f"{name}_trajectories.csv.gz"
    trace_file = gzip.open(trace_path, "wt", encoding="utf-8", newline="") if args.trajectories else nullcontext()
    with trace_file as stream:
        writer = None if stream is None else csv.DictWriter(stream, SCENARIO_COLUMNS + TRAJECTORY_COLUMNS)
        if writer is not None:
            writer.writeheader()
        episodes = evaluate(model, plant, args, writer)
    summary = summarise(episodes, plant)
    report = {
        "plant": args.plant, "time_unit": plant.time_unit, "sample_period": plant.dt,
        "algorithm": args.algorithm, "observation": args.observation, "seed": args.seed,
        "evaluation_seed": args.evaluation_seed, "delay_bounds": [args.d_min, args.d_max],
        "steps": model.num_timesteps, "device": str(model.device),
        "policy_class": type(model.policy).__name__,
        "checkpoint_sha256": checkpoint_digest(checkpoint),
        "summary": summary, "episodes": episodes,
    }
    (output / f"{name}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps({"checkpoint": name, **summary}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
