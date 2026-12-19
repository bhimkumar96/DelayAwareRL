# Delay-Aware RL Control of Nonlinear Switched Systems

[![tests](https://github.com/bhimkumar96/DelayAwareRL/actions/workflows/tests.yml/badge.svg)](https://github.com/bhimkumar96/DelayAwareRL/actions/workflows/tests.yml) [![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Simulation code, trained policies and supplementary material for the paper

> B. Kumar, K. Kruusamäe and A. K. Singh, *Delay-Aware Reinforcement Learning Control for Nonlinear Switched Systems with Unknown Modes and Time-Varying Input Delay*.

The proposed delay-aware RL controller regulates a switched process whose active mode and input delay are hidden. It knows the subsystem equations and the delay bounds. At each sample it

1. estimates the mode and the age of the applied command over all (mode, age) pairs from the measured transition,
2. stores the last five mode estimates and computes mode and age weights,
3. predicts the error at the first sample that a new command can affect,
4. applies a learned feedback law,
5. passes the command through a certified layer that guarantees local exponential stability for every switching signal, every delay sequence and every value of the learned parameters.

It is compared with SAC, PPO, DDPG and a predictor LQR on a switched CSTR and a Haldane bioreactor.

## Contents

```text
simulations/                 code of the paper
  unknown_feedback.py        process maps, estimator, memory, prediction, feedback law,
                             certified layer, policy search and predictor LQR
  unknown_scenarios.py       switching signals, delay patterns and initial states
  unknown_baselines.py       training of SAC, PPO and DDPG with the same estimates
  unknown_study.py           comparison, learning curves, held-out bank, components,
                             measurement noise and weight of the paired criterion
  unknown_figures.py         figures and tables (parts "main" and "supplementary")
  design.py, design.json     node matrices and constants of the certified layer
  pair_dual.py, pair_dual.json   dual certificate for the number of stored modes
  delay_feedback.py, plant_models.py, environment.py, variable_delay_*.py,
  mode_history*.py, centred_actor.py, rollouts.py, train.py
                             process models and shared training environments
  run_main.sh                reproduces the results of the paper
  unknown_results/           trained policies, baseline checkpoints, data, tables and figures
supplementary/
  Supplementary Material.pdf / .tex
  run_supplementary.py       reproduces the results of the supplementary material
tests/
  test_reproduction.py       quick checks against the stored results (about one minute)
```

## Quick check

```text
python -m pip install -r requirements.txt
python -m unittest discover tests
```

The tests verify the stored certificates and rerun closed-loop tests of the paper, comparing them with the stored results. They run automatically on every pull request.

## Reproducing the results

```text
sh simulations/run_main.sh
python supplementary/run_supplementary.py
```

The trained policies and baseline checkpoints are included, so the scripts only evaluate them. To train a policy again, move its file out of `simulations/unknown_results` (for example `cstr_1.json` or `checkpoints/cstr_1_sac.zip`). Training all policies takes several hours on a desktop computer. On Windows, run the scripts in a visible terminal and keep the computer awake, because background processes may be throttled.

`python simulations/design.py --synthesize` and `python simulations/pair_dual.py --synthesize` solve the matrix inequalities again (requires `cvxpy`). Without the flag, both scripts verify the stored certificates.

## Contributing

Improvements are welcome: bug fixes, faster code, new processes, new controllers and new baselines. Please read [CONTRIBUTING.md](CONTRIBUTING.md) for the structure of the code, the tests and how to open a pull request, and use the issue templates to report problems or suggest features. All contributors are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

The code is released under the MIT licence (see `LICENSE`).
