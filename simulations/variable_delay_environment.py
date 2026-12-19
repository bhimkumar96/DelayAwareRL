"""Tapped command history for a bounded, time-varying input delay.

At sample k the actuator applies the command issued at k - d[k]. Changing
the tap can repeat or skip an issued command. The controller receives the
current tap as actuator metadata in the aware observation.
"""
from __future__ import annotations

import math
from operator import index

import numpy as np
from gymnasium import spaces

from environment import DelaySwitchedEnv
from plant_models import Plant


TRAIN_DELAY_KINDS = ("iid", "bursts", "alternating")
_DELAY_KINDS = (*TRAIN_DELAY_KINDS, "mixed", "cyclic", "blocks")


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _delay_bounds(d_min, d_max):
    d_min = _positive_integer(d_min, "d_min")
    d_max = _positive_integer(d_max, "d_max")
    if d_min > d_max:
        raise ValueError("d_min must be no greater than d_max")
    return d_min, d_max


def make_delay_trace(kind, horizon, d_min, d_max, rng):
    """Draw delays for the horizon's transitions plus the final observation.

    The training mixture uses independent ages, short random holds, or
    alternating endpoints. Cyclic ages and long endpoint blocks are suitable
    for evaluation on delay patterns outside that mixture.
    """
    d_min, d_max = _delay_bounds(d_min, d_max)
    count = _positive_integer(horizon, "horizon") + 1
    if kind not in _DELAY_KINDS:
        raise ValueError(f"unknown delay pattern {kind!r}")
    if d_min == d_max:
        return np.full(count, d_min, dtype=int)
    if kind == "mixed":
        kind = str(rng.choice(TRAIN_DELAY_KINDS))
    if kind == "iid":
        return rng.integers(d_min, d_max + 1, size=count)
    if kind == "bursts":
        delays = np.empty(count, dtype=int)
        start = 0
        while start < count:
            end = min(start + int(rng.integers(2, 9)), count)
            delays[start:end] = rng.integers(d_min, d_max + 1)
            start = end
        return delays
    if kind == "cyclic":
        n_ages = d_max - d_min + 1
        return d_min + (np.arange(count) + rng.integers(n_ages)) % n_ages
    dwell = 1 if kind == "alternating" else max(2, count // 5)
    parity = (np.arange(count) // dwell + rng.integers(2)) % 2
    return np.where(parity == 0, d_min, d_max)


class VariableDelaySwitchedEnv(DelaySwitchedEnv):
    """Use a fixed-length issued-command buffer with a moving tap.

    The aware actor sees the same measurements and switching history as the
    history actor, plus the issued buffer, one-hot current age and normalised
    command selected by that age. The buffer actor sees the issued buffer
    without the age or selected command. No observation includes a future age.
    """

    def __init__(
        self,
        plant: str | Plant = "cstr",
        d_min: int = 1,
        d_max: int = 3,
        obs_mode: str = "aware",
        kind: str = "mixed",
        randomize: bool = True,
        reward_scale: float = 1.0,
        signal: np.ndarray | None = None,
        x0: np.ndarray | None = None,
        q0: np.ndarray | None = None,
        reset_profile: str = "broad",
        *,
        delay_kind: str = "mixed",
        delay_trace: np.ndarray | None = None,
        regulation_bonus: float = 0.0,
    ):
        self.d_min, self.d_max = _delay_bounds(d_min, d_max)
        if obs_mode not in ("aware", "buffer", "history"):
            raise ValueError("obs_mode must be 'aware', 'buffer', or 'history'")
        if delay_kind not in _DELAY_KINDS:
            raise ValueError(f"unknown delay pattern {delay_kind!r}")
        if not math.isfinite(regulation_bonus) or regulation_bonus < 0:
            raise ValueError("regulation_bonus must be finite and nonnegative")
        super().__init__(plant, self.d_max, obs_mode, kind, randomize, reward_scale,
                         signal, x0, q0, reset_profile)
        self.delay_kind = delay_kind
        self.regulation_bonus = regulation_bonus
        self._fixed_delays = None
        if delay_trace is not None:
            delays = np.asarray(delay_trace)
            if delays.shape != (self.P.N + 1,) or delays.dtype.kind not in "iu":
                raise ValueError("delay_trace must contain N + 1 integer ages")
            if np.any((delays < self.d_min) | (delays > self.d_max)):
                raise ValueError("delay_trace contains an age outside [d_min, d_max]")
            self._fixed_delays = delays.astype(int, copy=True)
        if q0 is not None:
            commands = np.asarray(q0, dtype=float)
            if commands.shape != (self.d_max,) or not np.all(np.isfinite(commands)):
                raise ValueError("q0 must contain d_max finite command deviations")
            physical = self.P.u_star + commands
            if np.any((physical < self.P.u_min) | (physical > self.P.u_max)):
                raise ValueError("q0 contains a command outside the actuator bounds")
            self.fixed_q0 = commands.copy()

        # The base reset calls obs() before this subclass draws the episode's
        # delay trace. This initial trace makes that internal observation valid.
        self._delays = np.full(self.P.N + 1, self.d_max, dtype=int)
        if self.obs_mode == "aware":
            n_ages = self.d_max - self.d_min + 1
            size = self.observation_space.shape[0] + n_ages + 1
            self.observation_space = spaces.Box(-5.0, 5.0, (size,), np.float32)

    @property
    def delay(self):
        """Age of the command selected for the current plant sample."""
        return int(self._delays[self.k])

    def obs(self):
        obs = super().obs()
        if self.obs_mode != "aware":
            return obs
        age = self.delay
        tap = np.zeros(self.d_max - self.d_min + 2, dtype=np.float32)
        tap[age - self.d_min] = 1.0
        tap[-1] = self.q[-age] / self.P.u_span
        return np.concatenate((obs, tap))

    def reset(self, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        if self._fixed_delays is None:
            self._delays = make_delay_trace(self.delay_kind, self.P.N, self.d_min,
                                            self.d_max, self.np_random)
        else:
            self._delays = self._fixed_delays
        if self.fixed_q0 is None:
            # Random pre-episode commands must also satisfy the actuator bounds.
            for i, deviation in enumerate(self.q):
                physical = self.P.u_star + deviation
                if physical < self.P.u_min or physical > self.P.u_max:
                    self.q[i] = self.P.clip_u(physical) - self.P.u_star
        info["delay"] = self.delay
        return self.obs(), info

    def _applied_command(self, command):
        applied = self.q[-self.delay]
        self.q.append(command)
        return applied

    def step(self, action):
        age = self.delay
        obs, reward, terminated, truncated, info = super().step(action)
        info["delay"] = age
        if (self.regulation_bonus and not terminated and
                np.all(np.abs(self.x - self.P.x_star) <= self.P.band)):
            reward += self.reward_scale * self.regulation_bonus
        return obs, reward, terminated, truncated, info
