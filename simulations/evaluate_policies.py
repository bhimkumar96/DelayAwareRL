"""All evaluation experiments of the paper (frozen policies, no training).

  python evaluate_policies.py            -> results/eval/*.npz, *.json
E1 nominal : nominal IC, periodic/ADT/arbitrary; open loop, SAC/PPO/DDPG (seed 1),
             model-based predictor reference (kappa o Pi).
E2 monte   : 50 random ICs x 3 switching classes x {SAC,PPO,DDPG} x seeds 1-3 (+ reference).
E3 sweep   : delay-aware vs delay-unaware PPO, 30 random ICs under ADT, seeds 1-3, all d.
E4 cert    : Lyapunov-Krasovskii functional V along learned trajectories, sampled policy
             error eps_pi = |pi_theta(z) - kappa(Pi_m(z))| on the local domain D, residuals.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictor_diagnostics import DOMAIN, Qf, Scaled  # noqa: E402
from rollouts import (ModelController, RLController, load_model, metrics, rollout,  # noqa: E402
                      scenario)
from train_all import NOMINAL, SEEDS, SWEEP  # noqa: E402
from plant_models import SWITCHING, make_plant  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "eval"
OUT.mkdir(parents=True, exist_ok=True)
KINDS = ("periodic", "adt", "arbitrary")
ALGOS = ("SAC", "PPO", "DDPG")
N_MC, N_SWEEP = 50, 30


def _ctrl(plant, name, d, seed=1, obs="aware", tag=""):
    P = make_plant(plant)
    if name == "open":
        return ModelController(P, d, "open"), "aware"
    if name == "ref":
        return ModelController(P, d, "ref"), "aware"
    return RLController(load_model(plant, name, obs, d, seed, tag=tag)), obs


def _strip(r):
    return {k: v for k, v in r.items() if k != "Z"}


# --------------------------------------------------------------------- E1
def e1(plant):
    d = NOMINAL[plant]
    out = {}
    for kind in KINDS:
        sig, x0 = scenario(plant, kind, 2026)
        for name in ("open", "ref") + ALGOS:
            c, obs = _ctrl(plant, name, d)
            r = rollout(plant, d, obs, c, sig, x0)
            out[f"{kind}_{name}"] = _strip(r)
        # delay-unaware PPO for the ablation figure
        c, obs = _ctrl(plant, "PPO", d, obs="unaware")
        out[f"{kind}_PPO-unaware"] = _strip(rollout(plant, d, obs, c, sig, x0))
    np.savez_compressed(OUT / f"{plant}_nominal.npz",
                        **{f"{k}__{f}": np.asarray(v) for k, r in out.items() for f, v in r.items()})
    return {k: metrics(r, plant) for k, r in out.items()}


# --------------------------------------------------------------------- E2
def _mc_job(args):
    plant, name, seed, kind = args
    d = NOMINAL[plant]
    c, obs = _ctrl(plant, name, d, seed)
    rows = []
    for i in range(N_MC):
        sig, x0 = scenario(plant, kind, 5000 + i, randomize_ic=True)
        rows.append(metrics(rollout(plant, d, obs, c, sig, x0), plant))
    return (plant, name, seed, kind, rows)


def e2(pool):
    jobs = [(p, a, s, k) for p in NOMINAL for k in KINDS for a in ALGOS for s in SEEDS]
    jobs += [(p, "ref", 1, k) for p in NOMINAL for k in KINDS]
    res = {}
    for plant, name, seed, kind, rows in pool.map(_mc_job, jobs):
        res.setdefault(plant, {}).setdefault(kind, {}).setdefault(name, {})[seed] = rows
    return res


# --------------------------------------------------------------------- E3
def _sweep_job(args):
    plant, d, obs, seed = args
    c, o = _ctrl(plant, "PPO", d, seed, obs)
    rows = []
    for i in range(N_SWEEP):
        sig, x0 = scenario(plant, "adt", 7000 + i, randomize_ic=True)
        rows.append(metrics(rollout(plant, d, o, c, sig, x0), plant))
    return (plant, d, obs, seed, rows)


def e3(pool):
    jobs = [(p, d, o, s) for p, ds in SWEEP.items() for d in ds for o in ("aware", "unaware") for s in SEEDS]
    res = {}
    for plant, d, obs, seed, rows in pool.map(_sweep_job, jobs):
        res.setdefault(plant, {}).setdefault(str(d), {}).setdefault(obs, {})[seed] = rows
    return res


# --------------------------------------------------------------------- E4
def e4(plant, cert):
    """V along learned ADT trajectories + sampled eps_pi on D (scaled units)."""
    d = NOMINAL[plant]
    c = next(x for x in cert[plant] if x["d"] == d)
    al, th = c["direct"]["alpha"], c["direct"]["theta"]
    Z = Scaled(plant, d); P = Z.P
    re = np.array(c["domain"]["r_e"]) / P.x_scale; rq = c["domain"]["r_q"] / P.u_span

    def V(e_abs, q_abs, m):
        e = e_abs / P.x_scale; q = np.asarray(q_abs) / P.u_span
        return Z.W(m, Z.Pi(e, q, m)) + Qf(q, al, th), e, q

    q_hat, mu_hat = c["direct"]["q_bar"], c["direct"]["mu_d"]
    out, eps, res, vtail = {}, {}, {}, {}
    for name in ALGOS:
        eps[name], res[name], vtail[name] = [], [], []
        tag = "long" if plant == "cstr" and name in ("SAC", "DDPG") else ""
        for seed in SEEDS:
            cc, obs = _ctrl(plant, name, d, seed, tag=tag)
            for i in range(10):
                sig, x0 = scenario(plant, "adt", 9000 + i, randomize_ic=True)
                r = rollout(plant, d, obs, cc, sig, x0)
                Vs, inD = [], []
                for k, (e_abs, q_abs, m, _) in enumerate(r["Z"]):
                    v, e, q = V(e_abs, q_abs, m)
                    Vs.append(v)
                    ok = bool(np.all(np.abs(e) <= re) and np.all(np.abs(q) <= rq))
                    inD.append(ok)
                    if ok:
                        a = (r["u"][k + 1] - P.u_star) / P.u_span
                        eps[name].append(abs(a - Z.kappa(Z.Pi(e, q, m), m)))
                terminal_q = np.r_[q_abs[1:], r["u"][-1] - P.u_star]
                terminal_V, _, _ = V(r["x"][-1] - P.x_star, terminal_q, r["mode"][-1])
                Vs.append(terminal_V)
                modes = r["mode"]
                for k in range(len(Vs) - 1):
                    if inD[k]:
                        s = int(modes[k + 1] != modes[k])
                        res[name].append(max(0.0, Vs[k + 1] / mu_hat ** s - q_hat * Vs[k]))
                vtail[name].append(float(np.max(Vs[len(Vs) // 2:])) if len(Vs) > 2 else np.nan)
                if seed == 1 and i == 0:
                    out[name] = dict(t=r["t"][:len(Vs)], V=np.array(Vs), mode=r["mode"][:len(Vs)])
    np.savez_compressed(OUT / f"{plant}_lyapunov.npz",
                        **{f"{n}__{k}": v for n, dd in out.items() for k, v in dd.items()})
    cfg = SWITCHING[plant]
    lam = -math.log(q_hat) - math.log(mu_hat) / cfg["Ta"]
    summ = {}
    for name in ALGOS:
        errors, residuals = eps[name], res[name]
        tails = [value for value in vtail[name] if math.isfinite(value)]
        summ[name] = dict(
            n_samples=len(errors),
            eps_max=float(np.max(errors)) if errors else None,
            eps_p95=float(np.percentile(errors, 95)) if errors else None,
            eps_mean=float(np.mean(errors)) if errors else None,
            n_residuals=len(residuals),
            delta_hat=float(np.max(residuals)) if residuals else None,
            delta_hat_p95=float(np.percentile(residuals, 95)) if residuals else None,
            reference_decay_diagnostic=lam,
            V_tail_max=float(np.max(tails)) if tails else None,
            V_tail_median=float(np.median(tails)) if tails else None,
        )
    return summ


def main():
    cert = json.loads((ROOT / "certificate" / "constants.json").read_text())
    with ProcessPoolExecutor(12) as pool:
        mc = e2(pool)
        (OUT / "monte_carlo.json").write_text(json.dumps(mc))
        print("E2 done", flush=True)
        sw = e3(pool)
        (OUT / "sweep.json").write_text(json.dumps(sw))
        print("E3 done", flush=True)
    nom = {p: e1(p) for p in NOMINAL}
    (OUT / "nominal_metrics.json").write_text(json.dumps(nom, indent=1))
    print("E1 done", flush=True)
    cs = {p: e4(p, cert) for p in NOMINAL}
    (OUT / "certificate_eval.json").write_text(json.dumps(cs, indent=1))
    print(json.dumps(cs, indent=1))


if __name__ == "__main__":
    main()
