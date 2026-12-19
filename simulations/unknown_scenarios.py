"""Test scenarios: every switching signal combined with every delay pattern."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from plant_models import make_signal
from variable_delay_environment import make_delay_trace

STATE_LIMITS = {"cstr": ((0., 300.), (1., 400.)), "bio": ((.1, 0.), (2.5, 4.))}
MODE_FAMILIES = ("periodic", "adt", "arbitrary")
DELAY_FAMILIES = ("iid", "bursts", "alternating", "blocks")
VALIDATION_SEED, VALIDATION_STARTS = 605_733, 4


@dataclass(frozen=True)
class Scenario:
    family: str
    delay_pattern: str
    case: int
    modes: np.ndarray
    ages: np.ndarray
    initial_state: np.ndarray


def standard_scenarios(plant, bounds, seed, starts):
    """The mode signal, the delay trace and the initial state use independent random streams."""
    for (i, family), (j, pattern), index in product(enumerate(MODE_FAMILIES), enumerate(DELAY_FAMILIES), range(starts)):
        streams = map(np.random.default_rng, np.random.SeedSequence((seed, i, j, index)).spawn(3))
        mode_rng, delay_rng, state_rng = streams
        yield Scenario(family, pattern, index, make_signal(family, plant, mode_rng),
                       make_delay_trace(pattern, plant.N, *bounds, delay_rng), plant.sample_ic(state_rng))
