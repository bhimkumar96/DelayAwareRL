"""Causal observations for control with a changing command age."""

from collections import deque

import numpy as np
from gymnasium import spaces

from variable_delay_environment import VariableDelaySwitchedEnv


HISTORY_LENGTH = 5
OBSERVATIONS = ("aligned", "flat", "delay", "modes", "raw")
CURRENT_OBSERVATION = "current"
TUNED_OBSERVATION = "tuned"


class ModeHistoryEnv(VariableDelaySwitchedEnv):
    """Keep the last five mode labels, prior to the current measured mode."""

    def __init__(self, plant, d_min, d_max, observation="aligned", *, initial_history=None,
                 mode_forecast=None, **kwargs):
        if observation not in (*OBSERVATIONS, CURRENT_OBSERVATION, TUNED_OBSERVATION):
            raise ValueError(f"Unknown observation {observation!r}")
        super().__init__(plant, d_min, d_max, obs_mode="buffer", **kwargs)
        self.observation = observation
        if mode_forecast is not None and observation != "delay":
            raise ValueError("The forecast uses the padded channels of the delay observation.")
        self.mode_forecast = mode_forecast
        self.previous_modes = deque(maxlen=HISTORY_LENGTH)
        self.modes = tuple(sorted(self.P.mode_params))
        self.mode_index = {mode: i for i, mode in enumerate(self.modes)}
        self.initial_history = () if initial_history is None else tuple(initial_history)
        if initial_history is not None and (len(self.initial_history) != HISTORY_LENGTH or
                                           any(mode not in self.modes for mode in self.initial_history)):
            raise ValueError(f"initial_history must contain {HISTORY_LENGTH} valid previous modes")
        self.one_hot = np.eye(len(self.modes), dtype=np.float32)
        self._encoded_contexts = {}
        self.age_count = self.d_max - self.d_min + 1
        self.physical_width = self.P.n + self.d_max + 1
        width = self.physical_width + len(self.modes) + self.age_count
        width += HISTORY_LENGTH * 3 * len(self.modes)
        if observation == CURRENT_OBSERVATION:
            width = self.P.n + len(self.modes)
        self.observation_space = spaces.Box(-5.0, 5.0, (width,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.previous_modes.clear()
        self.previous_modes.extend(self.initial_history)
        return super().reset(seed=seed, options=options)

    def _applied_command(self, command):
        self.previous_modes.appendleft(self.mode)
        return super()._applied_command(command)

    def _encode_context(self, current_mode, previous_modes, age):
        key = current_mode, tuple(previous_modes), age
        encoded = self._encoded_contexts.get(key)
        if encoded is not None:
            return encoded
        mode = self.one_hot[self.mode_index[current_mode]]
        age_code = np.zeros(self.age_count, dtype=np.float32)
        if self.observation != "modes":
            age_code[age - self.d_min] = 1.0

        history = np.zeros((HISTORY_LENGTH, 3, len(self.modes)), dtype=np.float32)
        if self.mode_forecast is not None:
            probabilities = self.mode_forecast(current_mode, previous_modes, age)
            history.flat[:len(probabilities)] = probabilities
        elif self.observation != "delay":
            labels = self.one_hot[[self.mode_index[m] for m in previous_modes]]
            if self.observation in ("aligned", TUNED_OBSERVATION):
                lags = np.arange(1, HISTORY_LENGTH + 1)
                relation = np.sign(lags - age) + 1
                history[np.arange(HISTORY_LENGTH), relation] = labels
            elif self.observation == "raw":
                # Zero padding matches the input width and norm of the aligned encoding.
                history[:, 0, :] = labels
            else:
                history[:] = labels[:, None, :] / np.sqrt(3.0)
        encoded = np.concatenate((mode, age_code, history.ravel()))
        self._encoded_contexts[key] = encoded
        return encoded

    def observe(self, state, current_mode, previous_modes, age, *, dtype=np.float32):
        """Encode a scaled state and its observed context with optional float64 precision."""
        if self.observation == CURRENT_OBSERVATION:
            mode = self.one_hot[self.mode_index[current_mode]]
            return np.concatenate((state[:self.P.n], mode), dtype=dtype)
        tapped_command = 0.0 if self.observation == "modes" else state[self.P.n + age - 1]
        context = self._encode_context(current_mode, previous_modes, age)
        return np.concatenate((state, [tapped_command], context), dtype=dtype)

    def mode_history(self):
        observed = tuple(self.previous_modes)
        return observed + (int(self.sig[0]),) * (HISTORY_LENGTH - len(observed))

    def scaled_state(self):
        return np.concatenate((self._se(self.x), np.asarray(self.q)[::-1] / self.P.u_span))

    def obs(self):
        return self.observe(self.scaled_state(), self.mode, self.mode_history(), self.delay)
