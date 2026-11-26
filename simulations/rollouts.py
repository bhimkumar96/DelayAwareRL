"""Load controllers and evaluate them on prescribed switching signals."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment import DelaySwitchedEnv  # noqa: E402
from plant_models import PredictorLQR, make_plant, make_signal  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "runs"


def load_model(plant, algo, obs, d, seed=1, tag=""):
    from stable_baselines3 import DDPG, PPO, SAC
    from train import TanhMeanPolicy

    cls = {"SAC": SAC, "PPO": PPO, "DDPG": DDPG}[algo.upper()]
    suffix = f"_{tag}" if tag else ""
    path = MODELS / f"{plant}_{algo.lower()}_{obs}_d{d}_s{seed}{suffix}.zip"
    custom_objects = {"policy_class": TanhMeanPolicy} if algo.upper() == "PPO" else None
    return cls.load(path, device="cpu", custom_objects=custom_objects)


class RLController:
    """Deterministic frozen actor acting on the augmented observation."""
    kind = "rl"

    def __init__(self, model):
        self.model = model

    def act(self, env):
        return float(self.model.predict(env.obs(), deterministic=True)[0][0])


class ModelController:
    """Open loop (u = u*) or the model-based predictor reference kappa_m o Pi_m."""

    def __init__(self, plant, d, kind="ref", use_predictor=True):
        self.kind = kind
        self.ref = PredictorLQR(plant, d, use_predictor=use_predictor) if kind == "ref" else None

    def act(self, env):
        if self.kind == "open":
            return 0.0
        P = env.P
        v = self.ref(env.x - P.x_star, list(env.q), env.mode)
        return v / P.u_span


def rollout(plant, d, obs, ctrl, signal, x0, q0=None):
    """Record the trajectory up to the horizon or the first state violation."""
    env = DelaySwitchedEnv(plant, d, obs, signal=signal, x0=x0,
                           q0=np.zeros(d) if q0 is None else q0, randomize=False)
    env.reset(seed=0)
    P = env.P
    time = [0.0]
    states = [env.x.copy()]
    # Pre-episode inputs at time zero. The command issued at sample k is
    # stored at k+1, alongside the plant state reached after that sample.
    issued = [P.u_star + (env.q[-1] if d > 0 else 0.0)]
    applied = [P.u_star + (env.q[0] if d > 0 else 0.0)]
    modes = [env.mode]
    actor_samples = []
    cost = 0.0
    failed = False
    for k in range(P.N):
        actor_samples.append((env.x - P.x_star, np.array(env.q, float), env.mode, env.obs()))
        a = ctrl.act(env)
        _, _, terminated, _, info = env.step(np.array([a]))
        time.append((k + 1) * P.dt)
        states.append(env.x.copy())
        issued.append(info["issued"])
        applied.append(info["applied"])
        modes.append(env.mode)
        cost += info["cost"]
        if terminated:
            failed = True
            break
    return dict(t=np.array(time), x=np.array(states), u=np.array(issued),
                u_applied=np.array(applied), mode=np.array(modes), failed=failed,
                cost=cost, Z=actor_samples, signal=np.asarray(signal))


def metrics(r, plant):
    P = make_plant(plant) if isinstance(plant, str) else plant
    e = r["x"] - P.x_star
    inside = np.all(np.abs(e) <= P.band, axis=1)
    ts = np.nan
    if not r["failed"]:
        for i in range(len(inside)):
            if np.all(inside[i:]):
                ts = float(r["t"][i])
                break
    rmse = np.sqrt(np.mean(e ** 2, axis=0))
    return dict(failed=bool(r["failed"]), rmse1=float(rmse[0]), rmse2=float(rmse[1]),
                settling=None if np.isnan(ts) else ts,
                final1=float(abs(e[-1, 0])), final2=float(abs(e[-1, 1])),
                tv=float(np.sum(np.abs(np.diff(r["u"])))), cost=float(r["cost"]))


def scenario(plant, kind, seed, randomize_ic=False):
    """Draw the switching signal and initial state for a paired comparison."""
    P = make_plant(plant)
    rng = np.random.default_rng(seed)
    sig = make_signal(kind, P, rng)
    x0 = P.sample_ic(rng) if randomize_ic else P.nominal_ic.copy()
    return sig, x0
