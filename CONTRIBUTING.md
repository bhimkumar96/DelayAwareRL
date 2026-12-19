# Contributing

Thank you for your interest in improving this code. Bug reports, questions, new processes, faster implementations and new controllers are all welcome.

## Getting started

```text
git clone https://github.com/bhimkumar96/DelayAwareRL.git
cd DelayAwareRL
python -m pip install -r requirements.txt
python -m unittest discover tests
```

The tests take about one minute. They verify the certificates of the certified layer and rerun some closed-loop tests of the paper, comparing them with the stored results in `simulations/unknown_results/episodes.csv`.

## Where to start in the code

| Task | File |
| --- | --- |
| Estimator, memory, prediction, feedback law, certified layer | `simulations/unknown_feedback.py` (`identify`, `weights`, `arrival`, `action`, `choose`) |
| Policy search (two-stage cross-entropy method) | `simulations/unknown_feedback.py` (`fit`, `trials`, `paired_change`) |
| Process models and switching | `simulations/plant_models.py`, `simulations/unknown_scenarios.py` |
| SAC, PPO and DDPG baselines | `simulations/unknown_baselines.py` |
| Certificates of the certified layer | `simulations/design.py`, `simulations/pair_dual.py` |
| Studies, figures and tables | `simulations/unknown_study.py`, `simulations/unknown_figures.py` |

### Adding a new process

The fast `numba` kernels are written for the two processes of the paper, each with two modes. The flag `cstr` selects the right-hand side (`rhs` in `delay_feedback.py`), the input scaling and integration steps (`flow` in `unknown_feedback.py`) and the node map of the certified layer (`child`). A new process therefore needs

1. its model in `plant_models.py`, returned by `make_plant`,
2. its right-hand side in `rhs`, and its input scaling and integration steps in `flow`,
3. its delay bounds in `BOUNDS` (`delay_feedback.py`) and its state limits in `STATE_LIMITS` (`unknown_scenarios.py`),
4. its entry in `SPEC` of `design.py`, followed by `python simulations/design.py --synthesize` (requires `cvxpy`),
5. training with `python simulations/unknown_feedback.py`.

Replacing the flag by a general process interface, so that any number of processes and modes can be added without changing the kernels, is a welcome contribution.

### Adding a new controller

A controller is any callable `controller(context, rows)` that returns the commands for the given runs. Use `Feedback` or `PredictorLQR` in `unknown_feedback.py` as examples. Every controller is evaluated with `rollout`, so it sees the same information and the same tests as the others.

## Suggested improvements

- A general process interface for the `numba` kernels (see above).
- Support for more than two modes in the candidate and node computations.
- Further baselines, for example other delay-aware or model-based RL methods.
- Faster training, for example by running the policy search on several processes at once.

## Reporting a problem

Open an issue with the bug report template. Please include the command you ran, the full error message, your operating system and the output of `python -m pip freeze`.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep each pull request focused on one change.
3. Run `python -m unittest discover tests` before opening the pull request. The same tests run automatically on GitHub.
4. If your change alters the stored results on purpose (for example, a new training setting), say so in the description, explain why, and regenerate the affected files in `simulations/unknown_results` with `simulations/run_main.sh` or `supplementary/run_supplementary.py`.
5. Add a test when you add a new feature.

### Style

- Python 3, NumPy-style vectorised code where possible. Code that is called at every sample should stay compatible with `numba`.
- Short docstrings that explain what a function computes and which quantity of the paper it corresponds to.
- No new dependencies unless they are needed; add any new one to `requirements.txt`.

## Reproducibility

The results of the paper must remain reproducible from the stored policies. Changes to random seeds, test cases or the evaluation in `rollout` change the published numbers, so they need a clear reason in the pull request.

## Conduct

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

By contributing, you agree that your contribution is released under the [MIT licence](LICENSE) of this repository.
