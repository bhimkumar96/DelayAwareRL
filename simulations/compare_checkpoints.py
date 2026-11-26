"""Held-out comparison of standard and tuned frozen actors.

This script never trains or selects a checkpoint.  It reports failures,
settling, state RMSE, input variation and cost on deterministic held-out
initial conditions and switching signals.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from rollouts import RLController, load_model, metrics, rollout
from plant_models import make_plant, make_signal


def evaluate(plant: str, algo: str, tag: str, n: int, seed: int, model_seed: int):
    P = make_plant(plant)
    d = {"cstr": 3, "bio": 8}[plant]
    model = load_model(plant, algo, "aware", d, model_seed, tag=tag)
    ctrl = RLController(model)
    rng = np.random.default_rng(seed)
    rows = []
    for kind in ("periodic", "adt", "arbitrary"):
        for _ in range(n):
            sig = make_signal(kind, P, rng)
            r = rollout(P, d, "aware", ctrl, sig, P.sample_ic(rng), np.zeros(d))
            rows.append((kind, metrics(r, P)))
    out = {}
    for kind in ("periodic", "adt", "arbitrary"):
        ms = [m for k, m in rows if k == kind]
        settled = [m["settling"] for m in ms if m["settling"] is not None]
        out[kind] = {
            "failed_pct": 100 * np.mean([m["failed"] for m in ms]),
            "settled_pct": 100 * len(settled) / len(ms),
            "median_settling": None if not settled else float(np.median(settled)),
            "rmse1": float(np.mean([m["rmse1"] for m in ms])),
            "rmse2": float(np.mean([m["rmse2"] for m in ms])),
            "tv": float(np.mean([m["tv"] for m in ms])),
            "cost": float(np.mean([m["cost"] for m in ms])),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="cstr", choices=["cstr", "bio"])
    ap.add_argument("--algo", required=True, choices=["SAC", "PPO", "DDPG"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=81173)
    ap.add_argument("--model-seed", type=int, default=1)
    a = ap.parse_args()
    print(json.dumps(evaluate(a.plant, a.algo, a.tag, a.n, a.seed, a.model_seed), indent=2))
