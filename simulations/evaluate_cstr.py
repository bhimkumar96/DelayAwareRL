"""Re-evaluate the three 300k-step CSTR SAC/DDPG seeds on paper cohorts."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rollouts import RLController, load_model, metrics, rollout, scenario

ROOT = Path(__file__).resolve().parent
KINDS = ("periodic", "adt", "arbitrary")
ALGOS = ("SAC", "DDPG")
SEEDS = (1, 2, 3)
N = 50


def job(args):
    algo, seed, kind = args
    ctrl = RLController(load_model("cstr", algo, "aware", 3, seed, tag="long"))
    rows = []
    for i in range(N):
        signal, x0 = scenario("cstr", kind, 5000 + i, randomize_ic=True)
        rows.append(metrics(rollout("cstr", 3, "aware", ctrl, signal, x0), "cstr"))
    return algo, seed, kind, rows


def summary(rows_by_seed):
    failed = np.array([100 * np.mean([r["failed"] for r in rows])
                       for rows in rows_by_seed])
    settled = np.array([100 * np.mean([r["settling"] is not None for r in rows])
                        for rows in rows_by_seed])
    cost = np.array([np.mean([r["cost"] for r in rows]) for rows in rows_by_seed])
    tv = np.mean([r["tv"] for rows in rows_by_seed for r in rows])
    settling = [r["settling"] for rows in rows_by_seed for r in rows
                if r["settling"] is not None]
    return {
        "failed_mean": float(np.mean(failed)), "failed_std": float(np.std(failed)),
        "settled_mean": float(np.mean(settled)), "settled_std": float(np.std(settled)),
        "settling_median": None if not settling else float(np.median(settling)),
        "tv_mean": float(tv), "cost_mean": float(np.mean(cost)),
        "cost_std": float(np.std(cost)),
    }


if __name__ == "__main__":
    jobs = [(a, s, k) for k in KINDS for a in ALGOS for s in SEEDS]
    raw = {k: {a: {} for a in ALGOS} for k in KINDS}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for algo, seed, kind, rows in pool.map(job, jobs):
            raw[kind][algo][str(seed)] = rows
    out = {k: {a: summary([raw[k][a][str(s)] for s in SEEDS])
               for a in ALGOS} for k in KINDS}
    (ROOT / "eval" / "cstr_long_monte_carlo.json").write_text(
        json.dumps({"summary": out, "raw": raw}, indent=1))
    print(json.dumps(out, indent=2))
