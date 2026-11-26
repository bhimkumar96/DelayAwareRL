"""Why do some trained actors not stabilize the plant?  (Section V, 'Analysis of the actors')

For every frozen actor at the nominal delay, the actor is linearized at the operating point
(e = 0, q = 0, mid-dwell context as met in training: 6 samples since the
last switch, one recent switch) and compared with the predictor reference
kappa_m o Pi_m of Theorem 4.1:
  * offset   : steady input u_off = pi(o_rest) issued at the operating point (input units);
  * gains    : static error gain sum_l dpi/de_{k-l} and queue gains dpi/dq^{(i)};
  * rho_m    : spectral radius of the linearized delayed closed loop in mode m
               (state: e_k..e_{k-4}, q_k); rho_m < 1 is needed for local stability;
  * eps_0    : |pi - kappa o Pi| at the operating point (= |u_off|, a lower bound on eps_pi);
  * gain_err : ||K_actor - K_ref|| / ||K_ref|| on the static (e, q) gains in scaled units;
  * sat      : fraction of saturated commands (|a| > 0.98) on 10 ADT test runs;
  * tail statistics on the same runs (second half): steady offset of e_2 and its standard
    deviation about that offset (oscillation).
  python actor_diagnostics.py [tag]  -> eval/diagnose{_tag}.json   (tag 'long': longer SAC/DDPG training)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment import HISTORY_LEN, DelaySwitchedEnv  # noqa: E402
from rollouts import RLController, load_model, rollout  # noqa: E402
from plant_models import PredictorLQR, make_plant, make_signal  # noqa: E402

ROOT = Path(__file__).resolve().parent
NOM = {"cstr": 3, "bio": 8}
L = HISTORY_LEN


def rest_obs_and_map(P, d, obs_mode, m):
    """Observation at rest and the linear map G: s -> obs, s = (e_k..e_{k-L+1}, q^(1..d))."""
    n = P.n
    ns = L * n + d
    rows, o0 = [], []

    def blk(lag):  # selector of e_{k-lag} scaled
        M = np.zeros((n, ns)); M[:, lag * n:(lag + 1) * n] = np.diag(1 / P.x_scale); return M
    rows.append(blk(0)); o0 += [0.0] * n                                   # se_k
    rows.append((blk(0) - blk(1)) / P.dt); o0 += [0.0] * n                 # rate
    if obs_mode == "aware":
        Q = np.zeros((d, ns)); Q[:, L * n:] = np.eye(d) / P.u_span
        rows.append(Q); o0 += [0.0] * d
    rows.append(np.zeros((4, ns))); o0 += [-1.0 if m == 1 else 1.0, 0.0, 0.6, 0.2]
    for lag in range(L - 1, -1, -1):                                       # hist: oldest first
        rows.append(blk(lag)); o0 += [0.0] * n
    rows.append(np.zeros((n + 1, ns))); o0 += [0.0] * (n + 1)
    return np.asarray(o0, np.float32), np.vstack(rows)


def actor_lin(model, o0, G, h=1e-3):
    f = lambda o: float(model.predict(o.astype(np.float32), deterministic=True)[0][0])  # noqa: E731
    a0 = f(o0)
    J = np.zeros(len(o0))
    for i in range(len(o0)):
        dp = o0.copy(); dp[i] += h
        dm = o0.copy(); dm[i] -= h
        J[i] = (f(dp) - f(dm)) / (2 * h)
    return a0, J @ G


def closed_loop(P, d, m, Kv):
    """v_k = Kv s_k (input units).  Returns the closed-loop matrix of s."""
    A, B = P.linearise(m)
    n, ns = P.n, L * P.n + d
    M = np.zeros((ns, ns))
    M[:n, :n] = A
    M[:n, L * n] = B[:, 0] if d > 0 else 0.0
    if d == 0:
        M[:n, :] += B @ Kv.reshape(1, -1)
    for lag in range(1, L):
        M[lag * n:(lag + 1) * n, (lag - 1) * n:lag * n] = np.eye(n)
    for i in range(d - 1):
        M[L * n + i, L * n + i + 1] = 1.0
    if d > 0:
        M[L * n + d - 1, :] = Kv
    return M


def ref_gain(P, d, m):
    ref = PredictorLQR(P, d)
    A, B = P.linearise(m)
    n = P.n
    K = ref.K[m]
    Kv = np.zeros(L * n + d)
    Kv[:n] = -(K @ np.linalg.matrix_power(A, d))[0]
    for i in range(1, d + 1):
        Kv[L * n + i - 1] = -(K @ np.linalg.matrix_power(A, d - i) @ B)[0, 0]
    return Kv


def static(Kv, P, d):
    n = P.n
    ke = sum(Kv[lag * n:(lag + 1) * n] for lag in range(L))
    return np.concatenate([ke, Kv[L * n:]])


def run_stats(P, d, obs, ctrl, rng, n_runs=10):
    """Saturation, total variation per sample and tail offset/oscillation of e_2 on ADT runs."""
    a_all, offs, oscs, tvs, fails = [], [], [], [], 0
    for _ in range(n_runs):
        sig = make_signal("adt", P, rng)
        r = rollout(P.name, d, obs, ctrl, sig, P.sample_ic(rng))
        a = (r["u"][1:] - P.u_star) / P.u_span
        a_all += list(np.abs(a))
        tvs.append(float(np.mean(np.abs(np.diff(r["u"][1:])))))
        if r["failed"]:
            fails += 1
            continue
        tail = r["x"][len(r["x"]) // 2:, 1] - P.x_star[1]
        offs.append(float(np.mean(tail))); oscs.append(float(np.std(tail)))
    return dict(sat=float(np.mean(np.asarray(a_all) > 0.98)), tv_per_sample=float(np.mean(tvs)),
                tail_offset=float(np.mean(np.abs(offs))) if offs else None,
                tail_osc=float(np.mean(oscs)) if oscs else None, failed=fails)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    out = {}
    for plant, d in NOM.items():
        if tag and plant != "cstr":
            continue
        P = make_plant(plant)
        out[plant] = {"ref": {}}
        Kref = {m: ref_gain(P, d, m) for m in (1, 2)}
        for m in (1, 2):
            out[plant]["ref"][f"rho{m}"] = float(max(abs(np.linalg.eigvals(closed_loop(P, d, m, Kref[m])))))
            out[plant]["ref"][f"static{m}"] = static(Kref[m], P, d).tolist()
            print(plant, "ref", m, out[plant]["ref"][f"rho{m}"])
        cases = ([(a, "aware") for a in ("SAC", "DDPG")] if tag else
                 [(a, "aware") for a in ("SAC", "PPO", "DDPG")] + [("PPO", "unaware")])
        for algo, obs in cases:
            key = algo if obs == "aware" else "PPO-unaware"
            rows = []
            for seed in (1, 2, 3):
                try:
                    model = load_model(plant, algo, obs, d, seed, tag)
                except FileNotFoundError:
                    continue
                ctrl = RLController(model)
                row = {"seed": seed}
                for m in (1, 2):
                    o0, G = rest_obs_and_map(P, d, obs, m)
                    a0, Ka = actor_lin(model, o0, G)
                    Kv = P.u_span * Ka
                    Ma = closed_loop(P, d, m, Kv)
                    row[f"offset{m}"] = float(P.u_span * a0)
                    row[f"rho{m}"] = float(max(abs(np.linalg.eigvals(Ma))))
                    sa, sr = static(Kv, P, d), static(Kref[m], P, d)
                    row[f"static{m}"] = sa.tolist()
                    sc = np.concatenate([P.x_scale / P.u_span, np.ones(d)])
                    row[f"gain_err{m}"] = float(np.linalg.norm((sa - sr) * sc) / np.linalg.norm(sr * sc))
                row.update(run_stats(P, d, obs, ctrl, np.random.default_rng(100 + seed)))
                rows.append(row)
                print(plant, key, json.dumps({k: v for k, v in row.items() if not k.startswith("static")}))
            out[plant][key] = rows
    (ROOT / "eval" / f"diagnose{'_' + tag if tag else ''}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
