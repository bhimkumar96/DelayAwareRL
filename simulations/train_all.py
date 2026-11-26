"""Train every actor used in the paper (skips models that already exist).

  python train_all.py --workers 28
Main study : SAC/PPO/DDPG, delay-aware, nominal delay, seeds 1-3, + delay-unaware PPO.
Delay sweep: PPO delay-aware vs delay-unaware, seeds 1-3.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
LOGS = HERE / "logs"
NOMINAL = {"cstr": 3, "bio": 8}
SWEEP = {"cstr": [1, 2, 3, 4, 5], "bio": [2, 4, 8, 12, 16]}
SEEDS = [1, 2, 3]


def jobs():
    out = []
    for plant, d in NOMINAL.items():          # slow off-policy jobs first
        for algo in ("SAC", "DDPG"):
            for s in SEEDS:
                out.append((plant, algo, d, "aware", s))
    for plant, ds in SWEEP.items():
        for d in sorted(ds, key=lambda x: x != NOMINAL[plant]):
            for obs in ("aware", "unaware"):
                for s in SEEDS:
                    out.append((plant, "PPO", d, obs, s))
    return out


def run(job):
    plant, algo, d, obs, s = job
    name = f"{plant}_{algo.lower()}_{obs}_d{d}_s{s}"
    if (RUNS / f"{name}.zip").exists():
        return name + " (exists)"
    with open(LOGS / f"{name}.log", "w") as f:
        subprocess.run([sys.executable, str(HERE / "train.py"), "--plant", plant, "--algo", algo,
                        "--d", str(d), "--obs", obs, "--seed", str(s)], stdout=f, stderr=subprocess.STDOUT,
                       cwd=HERE, env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                          MKL_NUM_THREADS="1"))
    if not (RUNS / f"{name}.zip").exists():
        return name + " (FAILED)"
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    J = jobs()
    print(len(J), "jobs", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(run, J):
            print("done", r, flush=True)
