"""Train one delay-aware (or delay-unaware) RL actor.

Example:
  python train.py --plant cstr --algo PPO --d 3 --obs aware --seed 1 --steps 300000
Models are saved to ../results/models/{plant}_{algo}_{obs}_d{d}_s{seed}.zip together
with a JSON training record.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment import DelaySwitchedEnv  # noqa: E402

from stable_baselines3 import DDPG, PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.noise import NormalActionNoise  # noqa: E402
from stable_baselines3.common.policies import ActorCriticPolicy  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "runs"
MODELS.mkdir(parents=True, exist_ok=True)

DEFAULT_STEPS = {"SAC": 60_000, "PPO": 500_000, "DDPG": 60_000}
TUNED_STEPS = {"SAC": 500_000, "PPO": 500_000, "DDPG": 500_000}


class TanhMeanPolicy(ActorCriticPolicy):
    """Gaussian PPO policy with a bounded (tanh) mean: pi_theta(o) in [-1,1]."""

    def _get_action_dist_from_latent(self, latent_pi):
        return self.action_dist.proba_distribution(torch.tanh(self.action_net(latent_pi)), self.log_std)


class StdAnneal(BaseCallback):
    def __init__(self, total, start=-1.0, end=-2.8):
        super().__init__(0); self.total, self.start, self.end = total, start, end

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        f = min(1.0, self.num_timesteps / self.total)
        with torch.no_grad():
            self.model.policy.log_std.fill_(self.start + (self.end - self.start) * f)


class NoiseAnneal(BaseCallback):
    """Reduce DDPG exploration after the replay buffer has broad coverage."""

    def __init__(self, noise, total, start=0.08, end=0.005):
        super().__init__(0)
        self.noise, self.total, self.start, self.end = noise, total, start, end

    def _on_step(self):
        f = min(1.0, self.num_timesteps / self.total)
        sigma = self.start + (self.end - self.start) * f
        self.noise._sigma = sigma * np.ones(1)
        return True


class ValidationCheckpoint(BaseCallback):
    """Select a frozen actor using fixed validation cases, never test cases."""

    def __init__(self, plant, d, obs, save_path, freq=25_000):
        super().__init__(0)
        from plant_models import make_plant, make_signal

        self.P, self.d, self.obs = make_plant(plant), d, obs
        self.save_path, self.freq, self.next_eval = Path(save_path), freq, freq
        self.best_score = np.inf
        rng = np.random.default_rng(27_031 + d)
        self.cases = []
        for kind in ("periodic", "adt", "arbitrary"):
            for _ in range(6):
                sig = make_signal(kind, self.P, rng)
                self.cases.append((sig, self.P.sample_ic(rng), np.zeros(d)))
        # Exact and local regulation cases explicitly check operating-point bias.
        for m in (1, 2):
            sig = np.full(self.P.N + 1, m, dtype=int)
            self.cases.append((sig, self.P.x_star.copy(), np.zeros(d)))
            self.cases.append((sig, self.P.x_star + 0.5 * self.P.band, np.zeros(d)))

    def _score(self):
        total = 0.0
        for sig, x0, q0 in self.cases:
            env = DelaySwitchedEnv(self.P, self.d, self.obs, signal=sig,
                                   x0=x0, q0=q0, randomize=False)
            observation, _ = env.reset(seed=0)
            steps = 0
            failed = False
            while steps < self.P.N:
                action = self.model.predict(observation, deterministic=True)[0]
                observation, _, term, trunc, info = env.step(action)
                total += info["cost"]
                steps += 1
                if term:
                    failed = True
                    break
                if trunc:
                    break
            if failed:
                total += 20.0 * (self.P.N - steps + 1)
            terminal_scaled = (env.x - self.P.x_star) / self.P.x_scale
            total += 25.0 * float(terminal_scaled @ terminal_scaled)
        return total / len(self.cases)

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.freq
            score = self._score()
            print(f"validation step={self.num_timesteps} score={score:.5f}", flush=True)
            if score < self.best_score:
                self.best_score = score
                self.model.save(self.save_path)
                print(f"saved validation-best score={score:.5f}", flush=True)
        return True

    def _on_training_end(self):
        score = self._score()
        if score < self.best_score:
            self.best_score = score
            self.model.save(self.save_path)


def model_name(plant, algo, obs, d, seed):
    return f"{plant}_{algo.lower()}_{obs}_d{d}_s{seed}"


def linear_schedule(initial):
    return lambda progress: initial * (0.1 + 0.9 * progress)


def build(algo, plant, d, obs, seed, profile="standard", *, env_factory=None,
          device=None, learning_rate=None, policy=None, policy_options=None):
    reset_profile = "anchored" if profile in ("tuned", "tuned2") else "broad"
    policy_options = policy_options or {}
    if env_factory is None:
        def env_factory(reward_scale):
            return DelaySwitchedEnv(plant, d, obs, "mixed", True,
                                    reward_scale=reward_scale, reset_profile=reset_profile)

    if algo == "PPO":
        def mk():
            return env_factory(1.0)

        venv = VecNormalize(DummyVecEnv([mk for _ in range(8)]), norm_obs=False, norm_reward=True, gamma=0.99)
        return PPO(policy or TanhMeanPolicy, venv, learning_rate=learning_rate or 3e-4,
                   n_steps=256, batch_size=256, n_epochs=10,
                   gae_lambda=0.95, gamma=0.99, clip_range=0.2, target_kl=0.03,
                   policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.0,
                                      **policy_options),
                   seed=seed, verbose=0, device=device or "cpu")
    env = env_factory(0.2 if algo == "DDPG" else 1.0)
    if algo == "SAC":
        tuned = profile == "tuned"
        return SAC(policy or "MlpPolicy", env,
                   learning_rate=learning_rate or (linear_schedule(3e-4) if tuned else 3e-4),
                   learning_starts=10_000 if tuned else 2000, batch_size=256,
                   buffer_size=500_000 if tuned else 200_000, tau=0.005, gamma=0.99,
                   ent_coef="auto_0.05" if tuned else "auto",
                   target_entropy=-2.0 if tuned else "auto",
                   policy_kwargs=dict(net_arch=[256, 256], **policy_options), seed=seed, verbose=0,
                   device=device or ("cuda" if tuned and torch.cuda.is_available() else "cpu"))
    if algo == "DDPG":
        tuned = profile in ("tuned", "tuned2")
        smooth = profile == "tuned2"
        noise = NormalActionNoise(np.zeros(1), (0.04 if smooth else (0.08 if tuned else 0.05)) * np.ones(1))
        model = DDPG(policy or "MlpPolicy", env,
                    learning_rate=learning_rate or
                    (linear_schedule(3e-5 if smooth else 5e-5) if tuned else 1e-4),
                    learning_starts=20_000 if smooth else (10_000 if tuned else 2000),
                    batch_size=512 if smooth else 256,
                    buffer_size=500_000 if tuned else 200_000,
                    tau=0.001 if smooth else (0.002 if tuned else 0.005),
                    gamma=0.99, train_freq=1, gradient_steps=1,
                    action_noise=noise,
                    policy_kwargs=(dict(net_arch=[128, 128], activation_fn=torch.nn.Tanh, **policy_options)
                                   if smooth else dict(net_arch=[256, 256], **policy_options)),
                    seed=seed, verbose=0,
                    device=device or ("cuda" if tuned and torch.cuda.is_available() else "cpu"))
        model._tuning_noise = noise
        return model
    raise ValueError(algo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="cstr")
    ap.add_argument("--algo", default="PPO")
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--obs", default="aware", choices=["aware", "unaware"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix of the saved model name (e.g. long)")
    ap.add_argument("--profile", default="standard", choices=["standard", "tuned", "tuned2"])
    a = ap.parse_args()
    algo = a.algo.upper()
    steps = a.steps or (TUNED_STEPS[algo] if a.profile in ("tuned", "tuned2") else DEFAULT_STEPS[algo])
    name = model_name(a.plant, algo, a.obs, a.d, a.seed) + (f"_{a.tag}" if a.tag else "")
    t0 = time.time()
    model = build(algo, a.plant, a.d, a.obs, a.seed, a.profile)
    callbacks = []
    if algo == "PPO":
        callbacks.append(StdAnneal(steps))
    if a.profile in ("tuned", "tuned2") and algo == "DDPG":
        callbacks.append(NoiseAnneal(model._tuning_noise, steps,
                                     start=0.04 if a.profile == "tuned2" else 0.08,
                                     end=0.003 if a.profile == "tuned2" else 0.005))
    if a.profile in ("tuned", "tuned2"):
        callbacks.append(ValidationCheckpoint(a.plant, a.d, a.obs,
                                              MODELS / name, max(20_000, steps // 20)))
    model.learn(steps, callback=callbacks or None)
    if a.profile == "standard":
        model.save(MODELS / name)
    rec = dict(name=name, plant=a.plant, algo=algo, d=a.d, obs=a.obs, seed=a.seed,
               steps=steps, profile=a.profile,
               wall_seconds=round(time.time() - t0, 1),
               versions=dict(torch=torch.__version__, sb3=__import__("stable_baselines3").__version__))
    (MODELS / f"{name}.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
