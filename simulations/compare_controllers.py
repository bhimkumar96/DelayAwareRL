"""E5: with and without the proposed design (nominal delay, all switching types).

Without the design : open loop (u = u*); delay-free LQ applied to the current error (model based,
                     no predictor); standard RL = PPO without the command queue.
With the design    : delay-aware PPO (proposed, model free); predictor reference kappa_m o Pi_m.
The test set is the one of E3 for ADT (seeds 7000+i) and the same seeds for the other types.
  python compare_controllers.py  -> eval/compare.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollouts import (ModelController, RLController, load_model, metrics, rollout,  # noqa: E402
                      scenario)
from train_all import NOMINAL, SEEDS  # noqa: E402
from plant_models import make_plant  # noqa: E402

ROOT = Path(__file__).resolve().parent
KINDS = ("periodic", "adt", "arbitrary")
N = 30
CTRLS = ("open", "lq_nopred", "rl_noqueue", "rl_queue", "ref")


def _job(args):
    plant, name, seed, kind = args
    d = NOMINAL[plant]
    P = make_plant(plant)
    if name == "open":
        c, obs = ModelController(P, d, "open"), "aware"
    elif name == "lq_nopred":
        c, obs = ModelController(P, d, "ref", use_predictor=False), "aware"
    elif name == "ref":
        c, obs = ModelController(P, d, "ref"), "aware"
    else:
        obs = "aware" if name == "rl_queue" else "unaware"
        c = RLController(load_model(plant, "PPO", obs, d, seed))
    rows = []
    for i in range(N):
        sig, x0 = scenario(plant, kind, 7000 + i, randomize_ic=True)
        rows.append(metrics(rollout(plant, d, obs, c, sig, x0), plant))
    return plant, name, seed, kind, rows


def summarize(rows_by_seed):
    def agg(f):
        v = [f(rows) for rows in rows_by_seed.values()]
        return float(np.mean(v)), float(np.std(v))
    fail = agg(lambda r: 100 * np.mean([x["failed"] for x in r]))
    sett = agg(lambda r: 100 * np.mean([x["settling"] is not None for x in r]))
    cost = agg(lambda r: np.mean([x["cost"] for x in r]))
    ts = [x["settling"] for r in rows_by_seed.values() for x in r if x["settling"] is not None]
    return dict(failed=fail, settled=sett, cost=cost, ts=float(np.median(ts)) if ts else None)


def _budget_job(args):
    """SAC / DDPG with the original (6e4) and the longer (3e5) training budget, CSTR."""
    algo, tag, seed, kind = args
    plant, d = "cstr", NOMINAL["cstr"]
    c = RLController(load_model(plant, algo, "aware", d, seed, tag))
    rows = []
    for i in range(N):
        sig, x0 = scenario(plant, kind, 7000 + i, randomize_ic=True)
        rows.append(metrics(rollout(plant, d, "aware", c, sig, x0), plant))
    return algo, tag or "short", seed, kind, rows


def budget():
    jobs = [(a, t, s, k) for a in ("SAC", "DDPG") for t in ("", "long") for s in SEEDS for k in KINDS]
    res = {}
    with ProcessPoolExecutor(12) as pool:
        for algo, tag, seed, kind, rows in pool.map(_budget_job, jobs):
            res.setdefault(kind, {}).setdefault(f"{algo}_{tag}", {})[seed] = rows
    out = {k: {c: summarize(v) for c, v in kk.items()} for k, kk in res.items()}
    (ROOT / "eval" / "budget.json").write_text(json.dumps(out, indent=1))
    for k in KINDS:
        for c, s in out[k].items():
            print(k, c, "fail %.1f±%.1f" % s["failed"], "settled %.1f±%.1f" % s["settled"],
                  "cost %.1f±%.1f" % s["cost"], "ts", s["ts"])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "long":
        return budget()
    jobs = [(p, c, s, k) for p in NOMINAL for k in KINDS for c in CTRLS
            for s in (SEEDS if c.startswith("rl") else (1,))]
    res = {}
    with ProcessPoolExecutor(12) as pool:
        for plant, name, seed, kind, rows in pool.map(_job, jobs):
            res.setdefault(plant, {}).setdefault(kind, {}).setdefault(name, {})[seed] = rows
    out = {p: {k: {c: summarize(v) for c, v in kk.items()} for k, kk in pk.items()} for p, pk in res.items()}
    (ROOT / "eval" / "compare.json").write_text(json.dumps(out, indent=1))
    for p in out:
        for k in KINDS:
            for c in CTRLS:
                s = out[p][k][c]
                print(p, k, c, "fail %.1f±%.1f" % s["failed"], "settled %.1f±%.1f" % s["settled"],
                      "cost %.1f±%.1f" % s["cost"], "ts", s["ts"])


if __name__ == "__main__":
    main()
