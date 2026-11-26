"""Numerical evaluation of the constants in Theorem 2 (delay-dependent stabilization).

All quantities are computed in scaled coordinates  e~ = S_x^{-1} e,  v~ = v / u_span,
so that ||zeta|| = ||(e~, q~)|| is dimensionless.  On the local domain
D = {|e_i| <= r_e,i, |q^(i)| <= r_q} we estimate by dense sampling (numerical estimate,
not an interval-arithmetic proof):
  c1, c2     : eigen bounds of the (scaled) LQR matrices P_m, W_m(p) = p'P_m p
  a, gamma_r : one-step decrease of the delay-free reference with input perturbation r
  L_kappa    : max ||K_m||
  mu0        : max_{m,j} lambda_max(P_m^{-1} P_j)
  L_Pi,c_inv : ||Pi_m(zeta)|| <= L_Pi ||zeta||,  ||zeta||^2 <= c_inv (||Pi_m||^2 + ||q||^2)
  Lambda_d   : mode-mismatch gain ||Pi_j - Pi_m|| <= Lambda_d ||zeta||
Analytic bounds (Theorem 2):  q_bar = max(a_eff + 2 alpha L_k^2 / c1, theta),
  mu_d = (sqrt(mu0) + Lambda_d sqrt(c2 / c_low))^2,  T_a^* = ln mu_d / (-ln q_bar).
Direct (sampled) values: q_hat = max V_m(z+)/V_m(z) for the reference closed loop
within a mode, mu_hat = max V_j(z)/V_m(z).  (alpha, theta) minimise T_a^*.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plant_models import PredictorLQR, make_plant  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "certificate"
OUT.mkdir(parents=True, exist_ok=True)

DOMAIN = {  # local verification domain (absolute units)
    "cstr": dict(r_e=np.array([0.01, 1.0]), r_q=1.5),
    "bio": dict(r_e=np.array([0.05, 0.10]), r_q=0.03),
}
GRID_A = np.linspace(0.02, 0.98, 25)
GRID_T = np.linspace(0.30, 0.995, 40)


class Scaled:
    def __init__(self, plant, d, gamma=0.99):
        self.P = make_plant(plant); P = self.P
        self.S = np.diag(P.x_scale); self.Si = np.linalg.inv(self.S); self.us = P.u_span
        self.d = d
        ref = PredictorLQR(P, d, gamma=gamma)
        self.Pm = {m: self.S @ ref.P[m] @ self.S for m in (1, 2)}
        self.Km = {m: ref.K[m] @ self.S / self.us for m in (1, 2)}

    def F(self, p, a, m):
        return self.Si @ self.P.F(self.S @ p, a * self.us, m)

    def Pi(self, e, q, m):
        p = e.copy()
        for a in q:
            p = self.F(p, a, m)
        return p

    def kappa(self, p, m):
        lo, hi = (self.P.u_min - self.P.u_star) / self.us, (self.P.u_max - self.P.u_star) / self.us
        return float(np.clip(-(self.Km[m] @ p)[0], lo, hi))

    def W(self, m, p):
        return float(p @ self.Pm[m] @ p)


def constants(plant, d, n=3000, seed=0):
    """Shrink the local domain by halving until the reference decrease a < 1 holds."""
    for k in range(6):
        c = _constants(plant, d, n, seed, 0.5 ** k)
        if c["a"] < 1:
            return c
    return c


def _constants(plant, d, n, seed, shrink):
    Z = Scaled(plant, d); P = Z.P
    dom = dict(r_e=DOMAIN[plant]["r_e"] * shrink, r_q=DOMAIN[plant]["r_q"] * shrink)
    rng = np.random.default_rng(seed)
    re = dom["r_e"] / P.x_scale; rq = dom["r_q"] / P.u_span
    c1 = min(np.linalg.eigvalsh(Z.Pm[m]).min() for m in (1, 2))
    c2 = max(np.linalg.eigvalsh(Z.Pm[m]).max() for m in (1, 2))
    mu0 = max(np.real(np.linalg.eigvals(np.linalg.solve(Z.Pm[m], Z.Pm[j]))).max()
              for m in (1, 2) for j in (1, 2))
    Lk = max(np.linalg.norm(Z.Km[m], 2) for m in (1, 2))
    S = []  # samples: e, q, Pi_1, Pi_2, successor data per mode
    a_max, LPi, cinv, Lam, ratios, pert = 0.0, 0.0, 0.0, 0.0, [], []
    r_bar = 0.25
    for i in range(n):
        # half uniform in the box, half on a smaller shell (near the origin)
        sc = 1.0 if i % 2 == 0 else 10 ** rng.uniform(-2, 0)
        e = rng.uniform(-1, 1, P.n) * re * sc
        q = rng.uniform(-1, 1, d) * rq * sc
        zn2 = float(e @ e + q @ q)
        pm = {m: Z.Pi(e, q, m) for m in (1, 2)}
        succ = {}
        for m in (1, 2):
            p = pm[m]
            LPi = max(LPi, float(p @ p) / zn2)
            cinv = max(cinv, zn2 / float(p @ p + q @ q))
            v = Z.kappa(p, m)
            pn = Z.F(p, v, m)
            Wp = Z.W(m, p)
            ratios.append(Z.W(m, pn) / Wp)
            r = float(rng.uniform(-1, 1) * r_bar)
            pert.append((Wp, Z.W(m, Z.F(p, v + r, m)), r))
            qn = np.concatenate([q[1:], [v]]) if d > 0 else q
            succ[m] = (Z.W(m, pn), qn)
        if d > 0:
            Lam = max(Lam, float(np.linalg.norm(pm[1] - pm[2])) / math.sqrt(zn2))
        S.append((q, {m: Z.W(m, pm[m]) for m in (1, 2)},
                  {m: Z.W(3 - m, pm[m]) for m in (1, 2)},  # unused
                  {j: Z.W(j, pm[j]) for j in (1, 2)}, succ))
    a = float(np.max(ratios))
    a_eff = a + 0.25 * (1 - a) if a < 1 else a
    gam_r = max(max(0.0, (Wn - a_eff * Wp) / (r * r)) for Wp, Wn, r in pert if abs(r) > 1e-9)
    c = dict(plant=plant, d=d, c1=c1, c2=c2, mu0=mu0, L_kappa=Lk, a=a, a_eff=a_eff,
             shrink=shrink, gamma_r=gam_r, L_Pi=math.sqrt(LPi), c_inv=cinv, Lambda_d=Lam, r_bar=r_bar,
             domain=dict(r_e=list(map(float, dom["r_e"])), r_q=dom["r_q"]))
    c.update(mismatch_bound(Z, d, re, rq, rng))
    c["analytic"] = optimise(c)
    c["direct"] = optimise_direct(c, S)
    return c


def mismatch_bound(Z, d, re, rq, rng, n=1500):
    """Sampled constants of Proposition (mode-mismatch bound):
    L_e, L_v (Lipschitz of F_m in state/input), varpi (mode difference gain), and
    the worst-case bound Lambda_d <= d(d+3)/2 * L^(d-1) * varpi."""
    P = Z.P
    # region of partial predictions: enlarge the error box by the growth over d steps
    Le = Lv = varpi = 0.0
    for _ in range(n):
        sc = 10 ** rng.uniform(-2, 0)
        y = rng.uniform(-1, 1, P.n) * re * sc * (1 + d)
        v = float(rng.uniform(-1, 1) * rq * sc)
        dy = rng.normal(size=P.n); dy *= 1e-4 * np.linalg.norm(re) / np.linalg.norm(dy)
        dv = 1e-4 * rq
        for m in (1, 2):
            Fy = Z.F(y, v, m)
            Le = max(Le, float(np.linalg.norm(Z.F(y + dy, v, m) - Fy) / np.linalg.norm(dy)))
            Lv = max(Lv, float(np.linalg.norm(Z.F(y, v + dv, m) - Fy) / dv))
        nz = math.sqrt(float(y @ y) + v * v)
        varpi = max(varpi, float(np.linalg.norm(Z.F(y, v, 1) - Z.F(y, v, 2))) / nz)
    L = max(1.0, Le, Lv)
    bound = d * (d + 3) / 2 * L ** (d - 1) * varpi if d > 0 else 0.0
    return dict(L_e=Le, L_v=Lv, varpi=varpi, Lambda_bound=bound, L_Pi_bound=(d + 1) * L ** d)


def derived(c, alpha, theta):
    d = c["d"]
    if d == 0:
        qbar = c["a_eff"]; cl = c["c1"] / c["c_inv"]
    else:
        qbar = max(c["a_eff"] + 2 * alpha * c["L_kappa"] ** 2 / c["c1"], theta)
        cl = min(c["c1"], alpha * theta ** (d - 1)) / c["c_inv"]
    mud = (math.sqrt(c["mu0"]) + c["Lambda_d"] * math.sqrt(c["c2"] / cl)) ** 2
    Ta = math.log(mud) / (-math.log(qbar)) if qbar < 1 else math.inf
    return dict(alpha=alpha, theta=theta, q_bar=qbar, c_low=cl, mu_d=mud, Ta_star=Ta,
                delta_coeff=c["gamma_r"] + (2 * alpha if d > 0 else 0.0))


def optimise(c):
    if c["a_eff"] >= 1:
        return dict(q_bar=c["a_eff"], mu_d=math.inf, Ta_star=math.inf)
    if c["d"] == 0:
        return derived(c, 0.0, 0.0)
    amax = c["c1"] * (1 - c["a_eff"]) / (2 * c["L_kappa"] ** 2)
    best = None
    for fa in GRID_A:
        for th in GRID_T:
            r = derived(c, fa * amax, th)
            if r["q_bar"] < 1 and (best is None or r["Ta_star"] < best["Ta_star"]):
                best = r
    return best


def Qf(q, alpha, theta):
    d = len(q)
    return alpha * sum(theta ** (d - 1 - i) * q[i] ** 2 for i in range(d))


def optimise_direct(c, S):
    d = c["d"]
    n = len(S)
    Wm = np.array([[s[1][1], s[1][2]] for s in S])            # W_m(Pi_m)
    Wn = np.array([[s[4][1][0], s[4][2][0]] for s in S])      # W_m(Pi_m(z+)) within mode m
    if d > 0:
        Q = np.array([s[0] for s in S]) ** 2
        Qn = np.stack([np.array([s[4][m][1] for s in S]) ** 2 for m in (1, 2)], 1)  # n x 2 x d
    best = None
    amax = c["c1"] * (1 - min(c["a_eff"], 0.999)) / (2 * c["L_kappa"] ** 2)
    grid = [(0.0, 0.0)] if d == 0 else [(fa * amax * 4, th) for fa in GRID_A for th in GRID_T]
    for alpha, theta in grid:
        if d > 0:
            w = alpha * theta ** (d - 1 - np.arange(d))
            Qz = Q @ w; Qnz = Qn @ w
        else:
            Qz = np.zeros(n); Qnz = np.zeros((n, 2))
        Vm = Wm + Qz[:, None]
        qh = float(np.max((Wn + Qnz) / Vm))
        mh = max(1.0, float(np.max((Wm[:, ::-1] + Qz[:, None]) / Vm)))
        Ta = math.log(mh) / (-math.log(qh)) if qh < 1 else math.inf
        if best is None or (Ta < best["Ta_star"]) or (best["q_bar"] >= 1 and qh < best["q_bar"]):
            best = dict(alpha=float(alpha), theta=float(theta), q_bar=qh, mu_d=mh, Ta_star=Ta)
    return best


def main():
    out = {}
    for plant, ds in (("cstr", [0, 1, 2, 3, 4, 5]), ("bio", [0, 2, 4, 8, 12, 16])):
        out[plant] = []
        for d in ds:
            c = constants(plant, d)
            out[plant].append(c)
            A, D = c["analytic"], c["direct"]
            print(plant, d, "s=%.3f a=%.3f mu0=%.3f Lam=%.3f (bound %.3g) | analytic q=%.3f mu=%.3g Ta*=%.3g | direct q=%.3f mu=%.3g Ta*=%.3g"
                  % (c["shrink"], c["a"], c["mu0"], c["Lambda_d"], c["Lambda_bound"], A["q_bar"], A["mu_d"], A["Ta_star"],
                     D["q_bar"], D["mu_d"], D["Ta_star"]), flush=True)
    (OUT / "constants.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
