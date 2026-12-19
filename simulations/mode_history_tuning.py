"""Fine-tune a delay-aware PPO actor while preserving its local feedback gain."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from stable_baselines3 import PPO

from centred_actor import GatedPPOPolicy
from mode_history import ModeHistoryEnv, TUNED_OBSERVATION
from mode_history_study import (
    DELAY_BOUNDS, RESULTS, STUDY_SEEDS, checkpoint_digest, checkpoint_name,
    evaluate, results_directory, summarise,
)
from plant_models import CentrifugalCompressor, make_plant
from train import build


VALIDATION_SEED = 623_571
HOLDOUT_SEED = 814_771
VALIDATION_CASES = 5
TRAINING_BUDGET = 65_536
VALIDATION_INTERVAL = 16_384
GATE_RADIUS = 0.06
LEARNING_RATE = 1e-4
TRACKING_WEIGHT = 0.22
MOVE_WEIGHT = 0.40
BOUNDARY_WEIGHT = 1.5
BOUNDARY_START = 0.65
VIOLATION_PENALTY = 6.0
LONG_HOLD_CHANCE = 0.30
LONG_HOLD_RANGE = (8, 24)
STATE_LIMITS = {
    "cstr": ((0.0, 300.0), (1.0, 400.0)),
    "bio": ((0.1, 0.0), (2.5, 4.0)),
    "compressor": CentrifugalCompressor.state_limits,
}


class RegulationTrainingEnv(ModeHistoryEnv):
    """Reward sustained tracking and smooth commands during delayed actuation."""

    def __init__(self, plant, bounds, reward_scale, tracking_weight, move_weight,
                 observation="aligned", *, synchronized_fraction=0.0, mode_forecast=None):
        super().__init__(plant, *bounds, observation, reward_scale=reward_scale,
                         reset_profile="anchored", regulation_bonus=0.5, mode_forecast=mode_forecast)
        lower, upper = np.asarray(STATE_LIMITS[plant.name])
        self.lower_margin = plant.x_star - lower
        self.upper_margin = upper - plant.x_star
        self.max_tap_move = 1 + self.d_max - self.d_min
        self.tracking_weight = tracking_weight
        self.move_weight = move_weight
        self.synchronized_fraction = synchronized_fraction

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        rng = self.np_random
        draw = rng.random()
        if draw < self.synchronized_fraction:
            short_age_mode = int(rng.choice(self.modes))
            self._delays = np.where(self.sig == short_age_mode, self.d_min, self.d_max)
            info["delay"] = self.delay
            return self.obs(), info
        if draw >= self.synchronized_fraction + LONG_HOLD_CHANCE:
            return observation, info
        lo, hi = LONG_HOLD_RANGE
        ages = np.empty(self.P.N + 1, dtype=int)
        start = 0
        while start < len(ages):
            stop = min(start + int(rng.integers(lo, hi + 1)), len(ages))
            ages[start:stop] = rng.integers(self.d_min, self.d_max + 1)
            start = stop
        self._delays = ages
        info["delay"] = self.delay
        return self.obs(), info

    def step(self, action):
        previous = self.q[-1]
        observation, reward, terminated, truncated, info = super().step(action)
        if terminated:
            return observation, reward - self.reward_scale * VIOLATION_PENALTY, terminated, truncated, info
        error = self.x - self.P.x_star
        tight_error = np.minimum(np.abs(error) / self.P.band, 8.0)
        tracking = np.sum(np.sqrt(1.0 + tight_error ** 2) - 1.0)
        fraction = np.where(error >= 0.0, error / self.upper_margin, -error / self.lower_margin)
        approach = np.maximum(0.0, (fraction - BOUNDARY_START) / (1.0 - BOUNDARY_START))
        movement = (self.q[-1] - previous) / self.P.u_span
        penalty = (self.tracking_weight * tracking
                   + self.move_weight * self.max_tap_move * movement ** 2
                   + (BOUNDARY_WEIGHT * approach) @ approach)
        return observation, float(reward - self.reward_scale * penalty), terminated, truncated, info


def build_from_checkpoint(source, plant, bounds, seed, tracking_weight, move_weight,
                          observation="aligned", *, synchronized_fraction=0.0, centred=True):
    def make_env(reward_scale):
        return RegulationTrainingEnv(
            plant, bounds, reward_scale, tracking_weight, move_weight, observation,
            synchronized_fraction=synchronized_fraction,
        )

    physical_width = ModeHistoryEnv(plant, *bounds).physical_width
    model = build(
        "PPO", plant.name, bounds[-1], observation, seed, env_factory=make_env,
        device="cpu", learning_rate=LEARNING_RATE, policy=GatedPPOPolicy,
        policy_options=dict(physical_width=physical_width, gate_radius=GATE_RADIUS, centred=centred),
    )
    loaded = model.policy.load_state_dict(source.policy.state_dict(), strict=False)
    anchor = model.policy.mlp_extractor.anchor_net
    expected_missing = {f"mlp_extractor.anchor_net.{name}" for name in anchor.state_dict()}
    if set(loaded.missing_keys) != expected_missing or loaded.unexpected_keys:
        raise ValueError(f"Incompatible PPO warm start: {loaded}")
    anchor.load_state_dict(model.policy.mlp_extractor.policy_net.state_dict())
    return model


def validation_record(model, plant, bounds, seed, cases, observation="aligned"):
    settings = SimpleNamespace(
        algorithm="PPO", observation=observation, seed=seed, d_min=bounds[0], d_max=bounds[1],
        evaluation_seed=VALIDATION_SEED, episodes_per_case=cases,
    )
    summary = summarise(evaluate(model, plant, settings, probe_stride=0), plant)
    variation = summary["mean_tv_completed"]
    objective = summary["mean_cost"]
    if variation is not None:
        objective += variation / plant.u_span
    return dict(**summary, validation_objective=objective)


def validation_key(record):
    return record["failed"], -record["settled_by_last_10_steps"], record["validation_objective"]


def tune(plant, bounds, seed, source_dir, output, steps, interval, validation_cases,
         tracking_weight, move_weight):
    name = checkpoint_name("PPO", "aligned", seed, *bounds)
    source_path = results_directory(plant.name, source_dir) / f"{name}.zip"
    source = PPO.load(source_path, device="cpu")
    model = build_from_checkpoint(source, plant, bounds, seed, tracking_weight, move_weight)
    output.mkdir(parents=True, exist_ok=True)
    name = checkpoint_name("PPO", TUNED_OBSERVATION, seed, *bounds)
    checkpoint = output / f"{name}.zip"
    records = [dict(steps=0, **validation_record(source, plant, bounds, seed, validation_cases))]
    print(f"{plant.name} seed {seed} validation before tuning: {records[0]}", flush=True)

    best_key = None
    best_steps = None
    for start in range(0, steps, interval):
        model.learn(total_timesteps=min(interval, steps - start), reset_num_timesteps=False)
        row = dict(steps=model.num_timesteps, **validation_record(model, plant, bounds, seed, validation_cases))
        records.append(row)
        key = validation_key(row)
        if best_key is None or key < best_key:
            model.save(checkpoint)
            best_key = key
            best_steps = model.num_timesteps
        print(f"{plant.name} seed {seed} validation: {row}", flush=True)

    report = {
        "plant": plant.name, "seed": seed, "delay_bounds": list(bounds),
        "source_steps": source.num_timesteps, "max_tuning_steps": steps,
        "selected_tuning_steps": best_steps, "validation_seed": VALIDATION_SEED,
        "validation_cases_per_combination": validation_cases,
        "gate_radius": GATE_RADIUS, "learning_rate": LEARNING_RATE,
        "tracking_weight": tracking_weight, "move_weight": move_weight,
        "boundary_weight": BOUNDARY_WEIGHT, "boundary_start": BOUNDARY_START,
        "violation_penalty": VIOLATION_PENALTY, "long_hold_chance": LONG_HOLD_CHANCE,
        "long_hold_range": LONG_HOLD_RANGE,
        "source_sha256": checkpoint_digest(source_path),
        "checkpoint_sha256": checkpoint_digest(checkpoint),
        "validation": records,
    }
    (output / f"{name}_validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant", choices=DELAY_BOUNDS, required=True)
    parser.add_argument("--seed", type=int, choices=STUDY_SEEDS["PPO"], required=True)
    parser.add_argument("--sources", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, help="Results root, shared by both plants.")
    parser.add_argument("--steps", type=int, default=TRAINING_BUDGET)
    parser.add_argument("--validate-every", type=int, default=VALIDATION_INTERVAL)
    parser.add_argument("--validation-cases", type=int, default=VALIDATION_CASES)
    parser.add_argument("--tracking-weight", type=float, default=TRACKING_WEIGHT)
    parser.add_argument("--move-weight", type=float, default=MOVE_WEIGHT)
    args = parser.parse_args(argv)
    rollout_size = 8 * 256
    if (args.steps < rollout_size or args.validate_every < rollout_size
            or args.steps % rollout_size or args.validate_every % rollout_size
            or args.validation_cases < 1):
        parser.error("Use positive multiples of 2048 for steps and checkpoint interval.")
    if not all(np.isfinite(weight) and weight >= 0.0 for weight in (args.tracking_weight, args.move_weight)):
        parser.error("Reward weights must be finite and nonnegative.")
    plant = make_plant(args.plant)
    output = results_directory(plant.name, args.output or RESULTS)
    tune(plant, DELAY_BOUNDS[plant.name], args.seed, args.sources, output,
         args.steps, args.validate_every, args.validation_cases, args.tracking_weight, args.move_weight)


if __name__ == "__main__":
    main()
