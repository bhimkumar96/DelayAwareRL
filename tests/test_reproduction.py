"""Quick checks that the code still reproduces the stored results of the paper.

Run from the repository root:  python -m unittest discover tests  (about one minute)
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SIM = Path(__file__).resolve().parents[1]/"simulations"
sys.path.insert(0, str(SIM))

from unknown_feedback import (BOUNDS, RESULTS, SEEDS, Feedback, PredictorLQR,  # noqa: E402
                              benchmark_cases, make_plant, rollout)

DESIGN = json.loads((SIM/"design.json").read_text())


class Certificates(unittest.TestCase):
    """The stored certificates of the certified layer are verified again."""

    def run_script(self, name):
        done = subprocess.run([sys.executable, name], cwd=SIM, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_node_matrices(self):
        self.run_script("design.py")

    def test_dual_certificate(self):
        self.run_script("pair_dual.py")

    def test_threshold_condition(self):
        """Theorem 1 requires c * tau_V >= rho for every learned policy."""
        for name in BOUNDS:
            for seed in SEEDS:
                tau_v = json.loads((RESULTS/f"{name}_{seed}.json").read_text())["weights"][11]
                self.assertGreaterEqual(DESIGN[name]["c"]*tau_v, DESIGN[name]["radius"])


class Reproduction(unittest.TestCase):
    """Closed-loop tests are run again and compared with simulations/unknown_results/episodes.csv."""

    episodes = pd.read_csv(RESULTS/"episodes.csv")

    def check(self, name, method, controller, count=4):
        plant = make_plant(name)
        cases = benchmark_cases(plant, 1)["main"][:count]
        e = self.episodes
        for case, run in zip(cases, rollout(controller, plant, cases)):
            row = e[(e.plant == name) & (e.seed == 1) & (e.controller == method) & (e.cohort == "main")
                    & (e.mode_family == case.family) & (e.delay_family == case.delay_pattern) & (e.case == case.case)]
            self.assertEqual(len(row), 1)
            row = row.iloc[0]
            np.testing.assert_allclose(run["mean_cost"], row.mean_cost, rtol=1e-9)
            np.testing.assert_allclose(run["settling"], row.settling, rtol=1e-9, equal_nan=True)

    def test_proposed_controller(self):
        for name in BOUNDS:
            w = json.loads((RESULTS/f"{name}_1.json").read_text())["weights"]
            self.check(name, "Delay-aware RL", Feedback(w))

    def test_predictor_lqr(self):
        for name in BOUNDS:
            self.check(name, "Predictor LQR", PredictorLQR(make_plant(name)))


if __name__ == "__main__":
    unittest.main()
