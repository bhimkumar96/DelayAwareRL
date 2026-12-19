"""All simulation studies of the manuscript.

python unknown_study.py [comparison|learning|components|weights|noise]
"""
import json
import sys
from itertools import product
from multiprocessing import Pool
import numpy as np
import pandas as pd
from unknown_scenarios import VALIDATION_SEED, VALIDATION_STARTS, standard_scenarios
from unknown_feedback import (BOUNDS, METHODS, NONLINEAR, RESULTS, SEEDS, TOL, Feedback, PredictorLQR, benchmark_cases, fit,
                              flow, make_plant, plant_data, rollout, summary)

RUNS, STARTS, BASE = 20, 20, 83_000_000       # scenarios used by no earlier study
WORKERS = 14
FORMS = {"Full controller": {}, "Latest mode only": dict(fixed={5: 0.}), "Uniform age weights": dict(fixed={6: 0.}),
         "No state prediction": dict(predict=False),
         "Error and register, no prediction": dict(predict=False, register=True),
         "No certified layer": dict(layer=False)}
HELDOUT = 91_000_000                          # shared test bank, used by no earlier study
WEIGHTS = (0., .2, .4, .6, .8, 1.)
NOISE = (0., .001, .002, .005, .01)


def controller(name, seed, method):
    if method == "Delay-aware RL":
        return Feedback(json.loads((RESULTS/f"{name}_{seed}.json").read_text())["weights"])
    if method == "Predictor LQR":
        return PredictorLQR(make_plant(name))
    import torch
    torch.set_num_threads(1)
    from unknown_baselines import load
    return load(name, seed, method)


# ---------------------------------------------------------------------- main comparison
def distinguishable(plant, run, case):
    """Samples at which another mode, and another pair, predicts a different transition."""
    params, cstr, _, scales = plant_data(plant)[:4]
    lo = BOUNDS[plant.name][0]
    mode, pair = [], []
    for k in range(len(run["mode_hat"])):
        command = {a: run["issued"][k-a+1] if k >= a else 0. for a in (lo, lo+1)}
        new = {(m, a): np.array(flow(*run["x"][k], command[a], params[m-1], cstr))/scales for m in (1, 2) for a in command}
        gap = {c: np.linalg.norm(new[c]-new[case.modes[k], case.ages[k]]) for c in new}
        mode.append(min(v for c, v in gap.items() if c[0] != case.modes[k]) > 1e-6)
        pair.append(min(v for c, v in gap.items() if c != (case.modes[k], case.ages[k])) > 1e-6)
    return np.array(mode, bool), np.array(pair, bool)


def compare_job(item):
    name, seed, method = item
    plant, policy = make_plant(name), controller(*item)
    episodes, curves = [], []
    for cohort, cases in benchmark_cases(plant, seed).items():
        for case, run in zip(cases, rollout(policy, plant, cases)):
            episodes.append(dict(plant=name, seed=seed, controller=method, cohort=cohort, mode_family=case.family,
                                 delay_family=case.delay_pattern, case=case.case, settled=bool(np.isfinite(run["settling"])),
                                 **{k: run[k] for k in ("failed", "settling", "mean_cost", "correct_mode", "correct_age")}))
            if method == METHODS[-1]:
                episodes[-1].update({k: run[k] for k in ("filtered", "changed", "margin", "inside", "gap")})
                by_mode, by_pair = distinguishable(plant, run, case)
                m = len(by_mode)
                right = run["mode_hat"] == case.modes[:m]
                both = right & (run["age_hat"] == case.ages[:m])
                episodes[-1].update(samples=m, mode_distinct=by_mode.sum(), mode_right=(right & by_mode).sum(),
                                    pair_distinct=by_pair.sum(), pair_right=(both & by_pair).sum())
            if seed == 1 and cohort == "main" and case.delay_pattern == "bursts" and case.case == 0:
                n = len(run["applied"])
                done = len(run["mode_hat"])
                for k in range(n+1):
                    # estimate available at sample k: it refers to the interval before k
                    known = 1 <= k <= done
                    curves.append(dict(plant=name, controller=method, mode_family=case.family, time=k*plant.dt,
                                       state_1=run["x"][k, 0], state_2=run["x"][k, 1],
                                       applied=plant.u_star+plant.u_span*run["applied"][k] if k < n else np.nan,
                                       mode=case.modes[min(k, n-1)], age=case.ages[min(k, n-1)],
                                       mode_hat=run["mode_hat"][k-1] if known else np.nan,
                                       age_hat=run["age_hat"][k-1] if known else np.nan,
                                       issued=run["issued"][k+1] if k < n else np.nan,
                                       proposed=run["proposed"][k] if k < len(run["proposed"]) else np.nan,
                                       V=run["V"][k] if k < len(run["V"]) else np.nan))
    return episodes, curves


def comparison():
    with Pool(WORKERS) as pool:
        results = pool.map(compare_job, product(BOUNDS, SEEDS, METHODS), chunksize=1)
    data = pd.DataFrame([row for r in results for row in r[0]])
    data.to_csv(RESULTS/"episodes.csv", index=False)
    pd.DataFrame([row for r in results for row in r[1]]).to_csv(RESULTS/"trajectories.csv", index=False)
    table = data.groupby(["plant", "controller", "cohort"], sort=False).agg(
        runs=("settled", "size"), settled=("settled", "sum"), violations=("failed", "sum"), mean_cost=("mean_cost", "mean"),
        median_settling=("settling", "median"), correct_mode=("correct_mode", "mean"), correct_age=("correct_age", "mean")).reset_index()
    table.to_csv(RESULTS/"comparison.csv", index=False)
    print(table.round(3).to_string())
    print(data[data.controller == METHODS[-1]].groupby("plant")[["samples", "mode_distinct", "mode_right", "pair_distinct", "pair_right"]].sum())


# ----------------------------------------------------------------------- learning curves
def learning_job(item):
    name, seed = item
    plant = make_plant(name)
    cases = tuple(standard_scenarios(plant, BOUNDS[name], VALIDATION_SEED, VALIDATION_STARTS))
    rows = []
    for method in ("SAC", "PPO", "DDPG"):
        data = json.loads((RESULTS/"checkpoints"/f"{name}_{seed}_{method.lower()}.json").read_text())
        for i, r in enumerate(data["curve"]):
            # transitions of the earlier checkpoint tests, which select the retained network
            rows.append(dict(plant=name, seed=seed, controller=method, **r, selection=i*len(cases)*plant.N))
    selection = 0
    for r in json.loads((RESULTS/f"{name}_{seed}.json").read_text())["curve"]:
        selection += r["validation_steps"]
        rows.append(dict(plant=name, seed=seed, controller="Delay-aware RL", steps=r["training_steps"], selection=selection,
                         **summary(rollout(Feedback(r["weights"]), plant, cases))))
    return rows


def learning():
    with Pool(6) as pool:
        rows = sum(pool.map(learning_job, product(BOUNDS, SEEDS), chunksize=1), [])
    pd.DataFrame(rows).to_csv(RESULTS/"learning_curves.csv", index=False)


# ----------------------------------------------------- ablation, weight and noise (CSTR)
def study_cases(plant):
    return tuple(standard_scenarios(plant, BOUNDS[plant.name], BASE, STARTS))


def trained(options, seed, name="cstr"):
    """Train and test one variant. Finished runs are read from disk."""
    path = RESULTS/"variants"/("_".join(f"{k}{v}" for k, v in sorted(options.items())).translate(str.maketrans("", "", "{}: "))+f"_{seed}.json")
    plant, predict, layer = make_plant(name), options.get("predict", True), options.get("layer", True)
    if path.exists():
        return json.loads(path.read_text())
    w, steps, _ = fit(name, seed, **options)
    row = summary(rollout(Feedback(w, predict, layer), plant, study_cases(plant)))
    noisy = summary(rollout(Feedback(w, predict, layer), plant, study_cases(plant), .005, 900+seed))
    row.update(noisy_settled=noisy["settled"], noisy_violations=noisy["violations"], noisy_cost=noisy["mean_cost"])
    row = {k: (int(v) if isinstance(v, (np.integer, bool)) else v) for k, v in row.items()}
    out = dict(seed=seed, **row, search_steps=steps, weights=json.dumps(w.tolist()), tol=TOL)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def component_job(item):
    form, seed = item
    return dict(form=form, **trained(FORMS[form], seed))


def linear_job(seed):
    """The full controller without its nonlinear gain. The first stage is identical for both."""
    plant, full = make_plant("cstr"), trained({}, seed)
    w = np.array(json.loads(full["weights"]))
    w[NONLINEAR[:-1]] = 0.                    # the threshold of the layer is kept
    noisy = summary(rollout(Feedback(w), plant, study_cases(plant), .005, 900+seed))
    return dict(form="H = 0", seed=seed, **summary(rollout(Feedback(w), plant, study_cases(plant))),
                noisy_settled=noisy["settled"], noisy_violations=noisy["violations"], noisy_cost=noisy["mean_cost"], weights=json.dumps(w.tolist()))


def weight_job(item):
    weight, seed = item
    return dict(weight=weight, **trained({} if weight == .2 else dict(weight=weight), seed))


def report(f, key, reference):
    g = f.groupby(key, sort=False)
    print(g.agg(settled=("settled", lambda v: 100*v.sum()/(RUNS*12*STARTS)), violations=("violations", lambda v: 100*v.sum()/(RUNS*12*STARTS)),
                cost=("mean_cost", "mean"), ts=("median_settling", "mean"),
                noisy=("noisy_settled", lambda v: 100*v.sum()/(RUNS*12*STARTS)), noisy_cost=("noisy_cost", "mean")).round(3))
    wide = f.pivot(index="seed", columns=key, values=["settled", "violations", "mean_cost", "median_settling", "noisy_settled"])
    for other in f[key].unique():
        if other != reference:
            for column in ("settled", "violations", "mean_cost", "median_settling", "noisy_settled"):
                d = (wide[column][reference]-wide[column][other]).dropna()
                print(f"  {reference} minus {other} {column}: {d.mean():.4f} t={d.mean()/(d.std()/np.sqrt(len(d))+1e-12):.2f}")


def components():
    with Pool(WORKERS) as pool:
        f = pd.DataFrame(pool.map(component_job, product(FORMS, range(1, RUNS+1)), chunksize=1))
        linear = pool.map(linear_job, range(1, RUNS+1), chunksize=1)
    f = pd.concat([f, pd.DataFrame(linear)], ignore_index=True)
    f.to_csv(RESULTS/"components.csv", index=False)
    report(f, "form", "Full controller")


def weights_study():
    with Pool(WORKERS) as pool:
        f = pd.DataFrame(pool.map(weight_job, product(WEIGHTS, range(1, RUNS+1)), chunksize=1))
    f.to_csv(RESULTS/"weights.csv", index=False)
    report(f, "weight", .2)


def noise_job(item):
    name, seed, method, level = item
    plant = make_plant(name)
    cases = benchmark_cases(plant, seed)["main"]
    return dict(plant=name, seed=seed, controller=method, noise=level, **summary(rollout(controller(name, seed, method), plant, cases, level, 900+seed)))


def noise():
    with Pool(WORKERS) as pool:
        f = pd.DataFrame(pool.map(noise_job, product(BOUNDS, SEEDS, METHODS, NOISE), chunksize=1))
    f.to_csv(RESULTS/"noise.csv", index=False)
    print(f.groupby(["plant", "controller", "noise"], sort=False)[["settled", "violations"]].sum().unstack().to_string())
    print(f.groupby(["plant", "controller", "noise"], sort=False)[["correct_mode", "correct_age"]].mean().unstack().round(3).to_string())


# ------------------------------------------------- shared held-out bank for all training runs
def heldout_job(item):
    name, seed, method = item
    plant = make_plant(name)
    cases = list(standard_scenarios(plant, BOUNDS[name], HELDOUT, 10))
    return [dict(plant=name, seed=seed, controller=method, mode_family=c.family, delay_family=c.delay_pattern, case=c.case,
                 settled=bool(np.isfinite(r["settling"])), failed=r["failed"], settling=r["settling"], mean_cost=r["mean_cost"])
            for c, r in zip(cases, rollout(controller(name, seed, method), plant, cases))]


def heldout():
    with Pool(WORKERS) as pool:
        rows = sum(pool.map(heldout_job, product(BOUNDS, SEEDS, METHODS), chunksize=1), [])
    pd.DataFrame(rows).to_csv(RESULTS/"heldout.csv", index=False)


if __name__ == "__main__":
    jobs = dict(comparison=comparison, learning=learning, components=components, weights=weights_study, noise=noise,
                heldout=heldout)
    for name in sys.argv[1:] or jobs:
        jobs[name]()
