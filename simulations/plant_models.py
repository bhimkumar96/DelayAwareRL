"""Switched nonlinear process models with input delay.

Three applications use the same interface:
  * CSTR   : two-mode exothermic reactor (Barkhordari Yazdi & Jahed-Motlagh, 2009),
             input = coolant temperature T_c, delayed by tau = d*DT.
  * BIO    : two-mode Haldane chemostat (Henson & Seborg kinetics),
             input = dilution rate D, delayed by tau = d*DT.

  * Compressor: two-mode Greitzer model, with the delayed outlet throttle gain.

The targets are open-loop unstable in every mode and each process shares a common equilibrium.

Notation follows the manuscript: e = x - x*, v = u - u*, queue q = (v_{k-d},...,v_{k-1}),
F_m(e, a) = exact sampled flow over one period with applied input deviation a,
Pi_m(e, q) = d-step predictor under the current mode m.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_are


def ph(s: float) -> float:
    """Pseudo-Huber penalty sqrt(1+s^2)-1 (quadratic near 0, linear far away)."""
    return math.sqrt(1.0 + s * s) - 1.0


@dataclass
class Plant:
    name: str
    n: int
    dt: float
    horizon: float
    x_star: np.ndarray
    u_star: float
    u_min: float
    u_max: float
    x_scale: np.ndarray          # observation / cost scaling of e
    time_unit: str
    substeps: int = 10
    mode_params: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ model
    def rhs(self, x, u, m):  # pragma: no cover - overridden
        raise NotImplementedError

    def flow(self, x, u, m):
        """Exact (RK4-resolved) sampled flow over one period with constant input u."""
        y0, y1 = float(x[0]), float(x[1])
        h = self.dt / self.substeps
        for _ in range(self.substeps):
            a0, a1 = self.rhs(y0, y1, u, m)
            b0, b1 = self.rhs(y0 + .5 * h * a0, y1 + .5 * h * a1, u, m)
            c0, c1 = self.rhs(y0 + .5 * h * b0, y1 + .5 * h * b1, u, m)
            d0, d1 = self.rhs(y0 + h * c0, y1 + h * c1, u, m)
            y0 += h * (a0 + 2 * b0 + 2 * c0 + d0) / 6
            y1 += h * (a1 + 2 * b1 + 2 * c1 + d1) / 6
        return np.array([y0, y1])

    def F(self, e, a, m):
        """Sampled error flow F_m(e, a)."""
        return self.flow(self.x_star + e, self.u_star + a, m) - self.x_star

    def predictor(self, e, q, m):
        """Pi_m(e, q): roll the queue (oldest first) through mode m."""
        p = np.asarray(e, float).copy()
        for a in q:
            p = self.F(p, float(a), m)
        return p

    # --------------------------------------------------------------- helpers
    @property
    def N(self):
        return int(round(self.horizon / self.dt))

    @property
    def u_span(self):
        return 0.5 * (self.u_max - self.u_min)

    def clip_u(self, u):
        return float(min(max(u, self.u_min), self.u_max))

    def stage_cost_x(self, e):  # pragma: no cover - overridden
        raise NotImplementedError

    def stage_cost_u(self, v):
        return 0.15 * (v / self.u_span) ** 2

    def admissible(self, x):  # pragma: no cover - overridden
        raise NotImplementedError

    def sample_ic(self, rng):  # pragma: no cover - overridden
        raise NotImplementedError

    # ------------------------------------------------- linearisation & LQR
    def linearise(self, m, h=1e-5):
        n = self.n
        A = np.zeros((n, n))
        for i in range(n):
            d = np.zeros(n); d[i] = h * max(1.0, abs(self.x_scale[i]))
            A[:, i] = (self.F(d, 0., m) - self.F(-d, 0., m)) / (2 * d[i])
        hu = h * self.u_span
        B = ((self.F(np.zeros(n), hu, m) - self.F(np.zeros(n), -hu, m)) / (2 * hu)).reshape(n, 1)
        return A, B

    def quadratic_cost(self):
        """Second-order expansion of the separable stage cost at the origin."""
        s = self.x_scale_cost
        Q = np.diag([0.5 / s[0][i] ** 2 + 0.1 * 0.5 / s[1][i] ** 2 for i in range(self.n)])
        R = np.array([[0.15 / self.u_span ** 2]])
        return Q, R

    def lqr(self, m, d, gamma=0.99):
        """Discounted LQR for the delay-free predictor problem of Theorem 1:
        stage cost l_x(p) + gamma^{-d} l_u(v), discount gamma."""
        A, B = self.linearise(m)
        Q, R = self.quadratic_cost()
        Rg = R * gamma ** (-d)
        As, Bs = math.sqrt(gamma) * A, math.sqrt(gamma) * B
        P = solve_discrete_are(As, Bs, Q, Rg)
        K = np.linalg.solve(Rg + Bs.T @ P @ Bs, Bs.T @ P @ As)
        return K, P, A, B


class CSTR(Plant):
    # k0 = e^25 = 7.2005e10 1/min (the published 7.2e10 to two digits) makes
    # (C_A, T, T_c) = (0.5, 350, 300) an exact common equilibrium of both modes.
    V, rho, Cp, DH, E, k0, UA = 100., 1000., .239, -5e4, 8750., math.exp(25.0), 5e4

    def __init__(self):
        super().__init__(name="cstr", n=2, dt=0.1, horizon=20.0,
                         x_star=np.array([0.5, 350.0]), u_star=300.0,
                         u_min=270.0, u_max=330.0,
                         x_scale=np.array([0.5, 20.0]), time_unit="min", substeps=12,
                         mode_params={1: (50., 1.5, 350.), 2: (200., .75, 350.)})
        # (coarse, fine) cost scales
        self.x_scale_cost = (np.array([0.1, 10.0]), np.array([0.02, 2.0]))
        self.labels = (r"$C_A$ (mol/L)", r"$T$ (K)")
        self.u_label = r"$T_c$ (K)"
        self.state_names = ("C_A", "T")
        self.u_name = "T_c"
        self.band = np.array([0.02, 2.0])

    def rhs(self, ca, t, tc, m):
        q, caf, tf = self.mode_params[m]
        r = self.k0 * math.exp(-self.E / max(t, 250.0)) * ca
        return (q / self.V * (caf - ca) - r,
                q / self.V * (tf - t) - self.DH / (self.rho * self.Cp) * r
                + self.UA / (self.rho * self.Cp * self.V) * (tc - t))

    def stage_cost_x(self, e):
        s1, s2 = self.x_scale_cost
        return (ph(e[0] / s1[0]) + ph(e[1] / s1[1])
                + 0.1 * (ph(e[0] / s2[0]) + ph(e[1] / s2[1])))

    def admissible(self, x):
        return bool(0.0 <= x[0] <= 1.0 and 300.0 <= x[1] <= 400.0 and np.all(np.isfinite(x)))

    def sample_ic(self, rng):
        return np.array([rng.uniform(0.30, 0.90), rng.uniform(325.0, 342.0)])

    nominal_ic = np.array([0.80, 340.0])


class Bioreactor(Plant):
    mu_max, Km, K1 = 0.53, 0.12, 0.4545

    def __init__(self):
        S_star = 1.5122427434350452
        X_star = 0.4 * (4.0 - S_star)
        super().__init__(name="bio", n=2, dt=0.5, horizon=80.0,
                         x_star=np.array([X_star, S_star]), u_star=0.3,
                         u_min=0.0, u_max=0.6,
                         x_scale=np.array([0.5, 1.0]), time_unit="h", substeps=8,
                         # (S_f, Y): feed concentration (g/L) and yield
                         mode_params={1: (4.0, 0.4), 2: (S_star + X_star / 0.5, 0.5)})
        self.x_scale_cost = (np.array([0.1, 0.2]), np.array([0.02, 0.04]))
        self.labels = (r"$X$ (g/L)", r"$S$ (g/L)")
        self.u_label = r"$D$ (1/h)"
        self.state_names = ("X", "S")
        self.u_name = "D"
        self.band = np.array([0.02, 0.04])

    def mu(self, S):
        S = max(S, 0.0)
        return self.mu_max * S / (self.Km + S + self.K1 * S * S)

    def rhs(self, X, S, D, m):
        Sf, Y = self.mode_params[m]
        mu = self.mu(S)
        return ((mu - D) * X, D * (Sf - S) - mu * X / Y)

    def stage_cost_x(self, e):
        s1, s2 = self.x_scale_cost
        return (ph(e[0] / s1[0]) + ph(e[1] / s1[1])
                + 0.1 * (ph(e[0] / s2[0]) + ph(e[1] / s2[1])))

    def admissible(self, x):
        return bool(0.1 <= x[0] <= 2.5 and 0.0 <= x[1] <= 4.0 and np.all(np.isfinite(x)))

    def sample_ic(self, rng):
        return np.array([rng.uniform(0.75, 1.25), rng.uniform(1.10, 1.90)])

    nominal_ic = np.array([1.15, 1.25])


class CentrifugalCompressor(Plant):
    """Two-state Greitzer surge model with a switched effective plenum volume.

    The compressor curve and the reference geometry use Shafieian et al.
    (2019), Table 1 and equations (1), (2) and (8).
    """

    H, W, psi_zero, duct_length, base_B = 0.18, 0.25, 0.30, 3.0, 1.8
    flow_target = 0.45
    state_limits = ((0.30, 0.56), (0.65, 0.74))
    initial_box = ((0.40, 0.50), (0.632, 0.666))

    def __init__(self):
        pressure = self.characteristic(self.flow_target)
        gain = self.flow_target / math.sqrt(pressure)
        super().__init__(name="compressor", n=2, dt=1.0, horizon=200.0,
                         x_star=np.array([self.flow_target, pressure]), u_star=gain,
                         u_min=gain - 0.30, u_max=gain + 0.30,
                         x_scale=np.array([0.15, 0.10]), time_unit="nondim.", substeps=8,
                         mode_params={1: 1.0, 2: 1.5})
        self.x_scale_cost = (np.array([0.07, 0.035]), np.array([0.010, 0.008]))
        self.band = self.x_scale_cost[1].copy()
        initial_flow = self.flow_target - 2.0 * self.band[0]
        self.nominal_ic = np.array([initial_flow, self.characteristic(initial_flow)])
        self.labels = (r"Flow $\Phi$", r"Pressure $\Psi$")
        self.u_label = r"Throttle $u$"
        self.state_names = ("Phi", "Psi")
        self.u_name = "u"
        self.pressure_gains = {
            mode: 1.0 / (4.0 * self.base_B**2 * self.duct_length * volume_ratio)
            for mode, volume_ratio in self.mode_params.items()
        }

    def characteristic(self, flow):
        offset = flow / self.W - 1.0
        return self.psi_zero + self.H * (1.0 + 1.5 * offset - 0.5 * offset**3)

    def rhs(self, flow, pressure, gain, mode):
        return ((self.characteristic(flow) - pressure) / self.duct_length,
                self.pressure_gains[mode] * (flow - gain * math.sqrt(max(0.0, pressure))))

    def stage_cost_x(self, e):
        coarse, fine = self.x_scale_cost
        return (ph(e[0] / coarse[0]) + ph(e[1] / coarse[1])
                + 0.1 * (ph(e[0] / fine[0]) + ph(e[1] / fine[1])))

    def admissible(self, x):
        lower, upper = self.state_limits
        return bool(lower[0] <= x[0] <= upper[0] and lower[1] <= x[1] <= upper[1])

    def sample_ic(self, rng):
        return np.array([rng.uniform(*bounds) for bounds in self.initial_box])


PLANTS = {"cstr": CSTR, "bio": Bioreactor, "compressor": CentrifugalCompressor}


def make_plant(name: str) -> Plant:
    return PLANTS[name]()


# ---------------------------------------------------------------- switching
def periodic_signal(N, dwell, first=1):
    return np.array([first if (k // dwell) % 2 == 0 else 3 - first for k in range(N + 1)], int)


def count_switches(sig, a, b):
    return int(np.sum(sig[a + 1:b + 1] != sig[a:b]))


def satisfies_adt(sig, N0, Ta):
    s = (sig[1:] != sig[:-1]).astype(int)
    c = np.concatenate([[0], np.cumsum(s)])
    L = len(sig)
    for a in range(L):
        # N(a,b) = c[b]-c[a] for b>=a
        b = np.arange(a, L)
        if np.any(c[b] - c[a] > N0 + (b - a) / Ta + 1e-12):
            return False
    return True


def adt_signal(N, Ta, N0, rng, lo=0.5, hi=1.8):
    """Random unequal dwells (some shorter than Ta) verified against the ADT bound."""
    for _ in range(1000):
        out, m = [], int(rng.integers(1, 3))
        while len(out) < N + 1:
            h = int(rng.integers(max(1, int(lo * Ta)), int(hi * Ta) + 1))
            out.extend([m] * h); m = 3 - m
        sig = np.array(out[:N + 1], int)
        if satisfies_adt(sig, N0, Ta):
            return sig
    raise RuntimeError("could not generate an ADT signal")


def arbitrary_signal(N, prob, rng):
    sig = [int(rng.integers(1, 3))]
    for _ in range(N):
        sig.append(3 - sig[-1] if rng.random() < prob else sig[-1])
    return np.array(sig, int)


SWITCHING = {
    # periodic dwell (samples), ADT (Ta samples, N0), arbitrary switch probability per sample
    "cstr": dict(dwell=10, Ta=12, N0=2, prob=0.12),
    "bio": dict(dwell=10, Ta=12, N0=2, prob=0.12),
    "compressor": dict(dwell=10, Ta=12, N0=2, prob=0.12),
}


def make_signal(kind, plant: Plant, rng):
    cfg = SWITCHING[plant.name]
    N = plant.N
    if kind == "periodic":
        return periodic_signal(N, cfg["dwell"], first=int(rng.integers(1, 3)))
    if kind == "adt":
        return adt_signal(N, cfg["Ta"], cfg["N0"], rng)
    if kind == "arbitrary":
        return arbitrary_signal(N, cfg["prob"], rng)
    raise ValueError(kind)


# ------------------------------------------------------- reference policies
class PredictorLQR:
    """Model-based reference kappa_m(Pi_m(e,q)) of Theorem 1 (used for analysis and
    as a model-based comparison; it is never used by the RL actor)."""

    def __init__(self, plant: Plant, d: int, gamma=0.99, use_predictor=True):
        self.plant, self.d, self.use_predictor = plant, d, use_predictor
        self.K, self.P = {}, {}
        for m in (1, 2):
            K, P, _, _ = plant.lqr(m, d if use_predictor else 0, gamma)
            self.K[m], self.P[m] = K, P

    def __call__(self, e, q, m):
        p = self.plant.predictor(e, q, m) if self.use_predictor else np.asarray(e, float)
        v = float(-(self.K[m] @ p)[0])
        return self.plant.clip_u(self.plant.u_star + v) - self.plant.u_star
