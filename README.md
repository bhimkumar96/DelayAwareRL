# DelayAwareRL

Research materials for *Delay-Aware Reinforcement Learning for Practical
Stabilisation of Nonlinear Switched Systems with Input Delay* by Bhim Kumar,
Karl Kruusamäe and Arun Kumar Singh.

- [Manuscript.pdf](Manuscript.pdf) is the paper. [Manuscript.tex](Manuscript.tex)
  is the IEEE LaTeX source.
- [simulations/figures](simulations/figures) contains the publication figures.
- [simulations/eval](simulations/eval) contains evaluation trajectories and metrics.
- [simulations/runs](simulations/runs) contains the frozen SAC, PPO and DDPG
  checkpoints and their training metadata.
- [simulations/certificate/constants.json](simulations/certificate/constants.json)
  contains the sampled predictor diagnostics.
- [CITATION.cff](CITATION.cff) provides citation metadata for this repository.

## Reproduce the application

Install the dependencies in `requirements.txt` in a Python environment.
Run these commands from `simulations/` to evaluate the supplied checkpoints
and regenerate the figures.

```text
python predictor_diagnostics.py
python evaluate_policies.py
python evaluate_cstr.py
python compare_controllers.py
python actor_diagnostics.py
python actor_diagnostics.py long
python manuscript_figures.py
```

`plant_models.py`, `environment.py` and `rollouts.py` define the plant
models, Gymnasium environment and evaluation loop. `train.py` defines the
learning procedure and `train_all.py` runs the standard training cohort.
The CSTR comparison also uses the supplied 300,000-step checkpoints.

The evaluation files include the 50-scenario comparison, the 30-scenario
ablation and the five-initial-condition trajectories. The diagnostics
are sampled numerical quantities.

## Build the paper

Run `pdflatex Manuscript.tex` twice from the repository root or run
`./build.ps1` in PowerShell. For Overleaf, use `Manuscript.tex` as the
main document and preserve the `simulations/figures/` path.
