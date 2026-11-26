"""Delay-augmented switched-process environment (augmented MDP of Section III).

Augmented state z_k = (e_k, q_k, xi_k):
  e_k  : plant error,
  q_k  : pending-command queue (v_{k-d}, ..., v_{k-1}), oldest first (physical memory),
  xi_k : finite causal memory of the actor (error history, mode/segment context).

obs_mode = "aware"   : observation contains q_k (proposed delay-aware RL);
obs_mode = "unaware" : identical observation without q_k (ablation).
The actor never receives the model, the delay-free predictor, or future modes.
"""
from __future__ import annotations

import math
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from plant_models import Plant, make_plant, make_signal

HISTORY_LEN = 5
R_MAX, COST_CAP_X, COST_CAP_U = 5.0, 8.0, 1.0


class DelaySwitchedEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, plant: str | Plant = "cstr", d: int = 3, obs_mode: str = "aware",
                 kind: str = "mixed", randomize: bool = True, reward_scale: float = 1.0,
                 signal: np.ndarray | None = None, x0: np.ndarray | None = None,
                 q0: np.ndarray | None = None, reset_profile: str = "broad"):
        self.P = make_plant(plant) if isinstance(plant, str) else plant
        self.d, self.obs_mode, self.kind = int(d), obs_mode, kind
        self.randomize, self.reward_scale = randomize, reward_scale
        if reset_profile not in ("broad", "anchored"):
            raise ValueError("reset_profile must be 'broad' or 'anchored'")
        self.reset_profile = reset_profile
        self.fixed_signal, self.fixed_x0, self.fixed_q0 = signal, x0, q0
        n = self.P.n
        dim = 2 * n + 4 + HISTORY_LEN * n + (n + 1)
        if obs_mode == "aware":
            dim += self.d
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, (dim,), np.float32)

    # ------------------------------------------------------------- utilities
    def _se(self, x):
        return np.clip((x - self.P.x_star) / self.P.x_scale, -5, 5)

    def stage_cost(self, e_next, v):
        lx = min(self.P.stage_cost_x(e_next), COST_CAP_X)
        lu = min(self.P.stage_cost_u(v), COST_CAP_U)
        return lx, lu

    def obs(self):
        P = self.P
        se = self._se(self.x)
        rate = np.clip((self.x - self.prev_x) / P.dt / P.x_scale, -5, 5)
        o = list(se) + list(rate)
        if self.obs_mode == "aware":
            o += [v / P.u_span for v in self.q]
        o += [-1.0 if self.mode == 1 else 1.0, self.switch_flag,
              min(self.dwell * P.dt / (10 * P.dt), 5.0), min(sum(self.switches) / 5.0, 1.0)]
        for h in self.hist:
            o += list(h)
        o += list(self.prev_segment)
        return np.asarray(o, np.float32)

    # ------------------------------------------------------------------ API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        P = self.P
        if self.fixed_signal is not None:
            self.sig = np.asarray(self.fixed_signal, int)
        else:
            kind = self.kind if self.kind != "mixed" else str(rng.choice(["periodic", "adt", "arbitrary"]))
            self.sig = make_signal(kind, P, np.random.default_rng(int(rng.integers(1, 2**31))))
        reset_draw = 1.0
        if self.fixed_x0 is not None:
            self.x = np.asarray(self.fixed_x0, float).copy()
        elif self.randomize:
            reset_draw = rng.random() if self.reset_profile == "anchored" else 1.0
            if reset_draw < 0.15:
                # Exact regulation state: directly trains the necessary local
                # condition pi(0)=0 without giving the actor a plant model.
                self.x = P.x_star.copy()
            elif reset_draw < 0.45:
                # Local starts improve coverage of the domain in which the
                # actor approximation and Lyapunov inequalities are checked.
                self.x = P.x_star + rng.normal(0.0, 0.75 * P.band, size=P.n)
            else:
                self.x = P.sample_ic(rng)
        else:
            self.x = P.nominal_ic.copy()
        if self.fixed_q0 is not None:
            self.q = deque([float(v) for v in self.fixed_q0], maxlen=max(self.d, 1))
        elif self.randomize:
            if self.reset_profile == "anchored" and reset_draw < 0.15:
                q_init = [0.0] * self.d
            elif self.reset_profile == "anchored" and reset_draw < 0.45:
                q_init = [float(rng.normal(0.0, 0.02 * P.u_span)) for _ in range(self.d)]
            else:
                q_init = [float(rng.uniform(-.2, .2) * P.u_span) for _ in range(self.d)]
            self.q = deque(q_init, maxlen=max(self.d, 1))
        else:
            self.q = deque([0.0] * self.d, maxlen=max(self.d, 1))
        if self.d == 0:
            self.q.clear()
        self.k = 0
        self.mode = int(self.sig[0])
        self.prev_x = self.x.copy()
        se = list(self._se(self.x))
        self.hist = deque([se for _ in range(HISTORY_LEN)], maxlen=HISTORY_LEN)
        self.prev_segment = [0.0] * (P.n + 1)
        self.seg_cost, self.seg_n, self.switch_flag, self.dwell = 0.0, 0, 0.0, 0
        self.switches = deque([0] * 20, maxlen=20)
        return self.obs(), {}

    def step(self, action):
        P = self.P
        a = float(np.clip(np.asarray(action, dtype=float).ravel()[0], -1.0, 1.0))
        v = P.clip_u(P.u_star + P.u_span * a) - P.u_star      # issued command deviation
        if self.d > 0:
            applied = self.q[0]
            self.q.append(v)                                   # deque(maxlen=d) drops oldest
        else:
            applied = v
        old_x, old_mode = self.x.copy(), self.mode
        self.x = P.flow(self.x, P.u_star + applied, old_mode)
        self.k += 1
        self.mode = int(self.sig[min(self.k, len(self.sig) - 1)])
        e = self.x - P.x_star
        lx, lu = self.stage_cost(e, v)
        cost = lx + lu
        self.prev_x = old_x
        se = list(self._se(self.x))
        self.hist.append(se)
        self.seg_cost += cost; self.seg_n += 1
        switched = int(self.mode != old_mode)
        self.switch_flag = float(switched); self.switches.append(switched)
        if switched:
            self.prev_segment = se + [math.tanh(-self.seg_cost / max(self.seg_n, 1) / 3.0)]
            self.seg_cost, self.seg_n, self.dwell = 0.0, 0, 0
        else:
            self.dwell += 1
        bad = not P.admissible(self.x)
        trunc = self.k >= P.N
        reward = self.reward_scale * (R_MAX - R_MAX * cost / COST_CAP_X)
        info = {"issued": P.u_star + v, "applied": P.u_star + applied, "cost": cost}
        return self.obs(), float(reward), bool(bad), bool(trunc), info
