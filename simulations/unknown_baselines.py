"""Train SAC, PPO and DDPG with the estimates and the memory used by the proposed controller.

python unknown_baselines.py PLANT SEED METHOD
"""
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import DDPG, PPO, SAC
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv
from mode_history_tuning import RegulationTrainingEnv
from train import StdAnneal, build
from unknown_scenarios import VALIDATION_SEED, VALIDATION_STARTS, standard_scenarios
from unknown_feedback import BOUNDS, MEMORY, RESULTS, TOL, Neural, encode, flow, identify, make_plant, plant_data, rollout, shift, summary

STEPS, CHECK_EVERY, N_ENVS = 983_040, 65_536, 8
REWARD_WEIGHTS = dict(cstr=(.40, .55), bio=(.32, .35))          # tracking and command change
LEARNERS = dict(SAC=SAC, PPO=PPO, DDPG=DDPG)


class EstimatedEnv(RegulationTrainingEnv):
    """Training process in which the agent sees the estimated and not the true mode and delay."""
    def __init__(self, name):
        plant = make_plant(name)
        self.data = plant_data(plant)
        params, cstr = self.data[:2]
        plant.flow = lambda x, u, m: np.array(flow(x[0], x[1], (u-plant.u_star)/plant.u_span, params[m-1], cstr))
        self.seen = None
        super().__init__(plant, BOUNDS[name], 1., *REWARD_WEIGHTS[name], observation="raw", synchronized_fraction=.2)
        self.observation_space = spaces.Box(-5., 5., (2+self.d_max+3+2*MEMORY,), np.float32)

    def reset(self, *, seed=None, options=None):
        self.seen = None
        _, info = super().reset(seed=seed, options=options)
        self.seen = None                         # discard estimates made while the trace was drawn
        return self.obs(), info

    def obs(self):
        register = np.array(self.q, float)[::-1]/self.P.u_span
        if self.seen is None or self.k == 0:
            self.memory, self.mode_hat, self.age_hat = np.zeros(MEMORY, np.int64), 0, 0
        elif self.k != self.seen[0]:
            _, z, old = self.seen
            params, cstr, _, scales = self.data[:4]
            self.mode_hat, self.age_hat = identify(*z, *self.x, old, params, cstr, scales, self.mode_hat, self.age_hat, TOL)
            shift(self.memory, self.mode_hat)
        self.seen = (self.k, self.x.copy(), register)
        return encode(self.P, self.x, register, self.memory, self.age_hat)


def build_learner(name, seed, method):
    if method == "PPO":
        return build("PPO", name, BOUNDS[name][1], "raw", seed, env_factory=lambda scale: EstimatedEnv(name), device="cpu")
    env = DummyVecEnv([lambda: EstimatedEnv(name) for _ in range(N_ENVS)])
    common = dict(learning_starts=4096, batch_size=256, buffer_size=200_000, train_freq=1, gradient_steps=1, gamma=.99,
                  tau=.005, policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    if method == "SAC":
        return SAC("MlpPolicy", env, learning_rate=3e-4, ent_coef="auto_0.1", target_entropy=-2., **common)
    return DDPG("MlpPolicy", env, learning_rate=1e-4, action_noise=NormalActionNoise(np.zeros(1), np.full(1, .06)), **common)


def checkpoint(name, seed, method):
    return RESULTS/"checkpoints"/f"{name}_{seed}_{method.lower()}.zip"


def load(name, seed, method):
    return Neural(LEARNERS[method].load(checkpoint(name, seed, method), device="cpu"))


def main(name, seed, method):
    torch.set_num_threads(1)
    path, clock = checkpoint(name, seed, method), perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    plant = make_plant(name)
    cases = tuple(standard_scenarios(plant, BOUNDS[name], VALIDATION_SEED, VALIDATION_STARTS))
    model = build_learner(name, seed, method)
    callback = StdAnneal(STEPS, start=-1.05, end=-2.6) if method == "PPO" else None
    best, curve = None, []
    for _ in range(0, STEPS, CHECK_EVERY):
        model.learn(total_timesteps=CHECK_EVERY, callback=callback, reset_num_timesteps=False)
        r = dict(steps=model.num_timesteps, **summary(rollout(Neural(model), plant, cases)))
        key = r["violations"], -r["settled"], r["mean_cost"]
        if best is None or key < best:
            model.save(path)
            best, chosen = key, r["steps"]
        curve.append(r)
        print(name, seed, method, r, flush=True)
    path.with_suffix(".json").write_text(json.dumps(dict(plant=name, seed=seed, controller=method, selected_steps=chosen,
                                                         curve=curve, seconds=perf_counter()-clock), indent=2))


if __name__ == "__main__":
    if not checkpoint(sys.argv[1], int(sys.argv[2]), sys.argv[3]).with_suffix(".json").exists():
        main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
