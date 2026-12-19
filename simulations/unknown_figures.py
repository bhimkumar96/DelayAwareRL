"""Figures and tables of the manuscript, from the files in unknown_results."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from unknown_feedback import BASE, BOUNDS, FAMILIES, METHODS, RESULTS, Feedback, benchmark_cases, make_plant, rollout

plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": .6,
                     "axes.grid": True, "grid.linestyle": "--", "grid.linewidth": .4, "grid.alpha": .5})
STYLES = dict(zip(METHODS, [("#2873b8", (0, (5, 2))), ("#b76700", (0, (3, 1, 1, 1))), ("#95549f", (0, (1, 1))),
                            ("#373a41", (0, (7, 2, 1, 2))), ("#00836b", "-")]))
OURS, PLANTS = METHODS[-1], dict(cstr="CSTR", bio="Bioreactor")
TRUE, ESTIMATE = dict(color="black", lw=.9), dict(color="#c8102e", lw=1., ls=(0, (3, 1.5)))


def save(fig, name):
    for fmt in ("pdf", "png"):
        fig.savefig(RESULTS/f"{name}.{fmt}", dpi=400, facecolor="white")
    plt.close(fig)


def strip(name, entries):
    """One legend placed above the subfigures."""
    fig = plt.figure(figsize=(1.12*len(entries), .22))
    fig.legend([plt.Line2D([], [], **style) for _, style in entries], [label for label, _ in entries], loc="center",
               ncol=len(entries), frameon=False, handlelength=2.6, columnspacing=1.5)
    save(fig, name)


def line(method):
    colour, ls = STYLES[method]
    return dict(color=colour, ls=ls, lw=1.4 if method == OURS else 1.)


def panel(rows, ratios, height, left=.215):
    fig, axes = plt.subplots(rows, 1, figsize=(2.32, height), sharex=True, gridspec_kw={"height_ratios": ratios})
    fig.subplots_adjust(top=.985, hspace=.2, left=left, right=.965, bottom=.38/height)
    return fig, axes


def finish(fig, axes, plant, labels):
    for ax, label in zip(axes, labels):
        ax.set(xlim=(0, plant.horizon), xticks=np.linspace(0, plant.horizon, 5))
        ax.tick_params(length=2)
        ax.set_ylabel(label)
    axes[-1].set_xlabel(f"Time ({plant.time_unit})", labelpad=1)
    fig.align_ylabels(axes)


WINDOW = dict(cstr=(10., [0, 2, 4, 6, 8, 10]), bio=(40., [0, 10, 20, 30, 40]))


def responses(frame, name):
    """First part of one test per switching signal: hidden signals, states and applied input of all controllers.
    The axes are set by the controllers that stay in the state set; an exit is marked at the edge of the axis."""
    p = make_plant(name)
    limit, ticks = WINDOW[name]
    for family in FAMILIES:
        fig, axes = panel(5, [.38, .38, 1, 1, 1], 4.0)
        data = frame[(frame.plant == name) & (frame.mode_family == family) & (frame.time <= limit+1e-9)]
        full = data[data.controller == data.groupby("controller").size().idxmax()]
        for ax, key, (lo, hi) in zip(axes, ("mode", "age"), ((1, 2), BOUNDS[name])):
            ax.stairs(full[key].to_numpy()[:-1], full.time, baseline=None, **TRUE)
            ax.set(yticks=[lo, hi], ylim=(lo-.3, hi+.3))
        n = full.time.size
        kept = [m for m in METHODS if (data.controller == m).sum() == n]
        for i, key in enumerate(("state_1", "state_2", "applied")):
            ax = axes[i+2]
            values = data[data.controller.isin(kept)][key].dropna()
            centre = p.x_star[i] if i < 2 else p.u_star
            if i < 2:
                ax.axhspan(p.x_star[i]-p.band[i], p.x_star[i]+p.band[i], fc="#e3e3e3", lw=0)
            span = max(values.max()-centre, centre-values.min(), (p.band[i] if i < 2 else 0)*3)
            ax.set_ylim(centre-1.12*span, centre+1.12*span) if i == 2 else ax.set_ylim(values.min()-.12*span, values.max()+.12*span)
        for method in sorted(METHODS, key=lambda m: m == OURS):          # proposed controller on top
            run = data[data.controller == method]
            t = run.time.to_numpy()
            style = line(method) | (dict(lw=1.5, zorder=5) if method == OURS else dict(lw=.8, alpha=.9))
            for i, key in enumerate(("state_1", "state_2", "applied")):
                ax, y = axes[i+2], run[key].to_numpy()
                (ax.stairs(y[:-1], t, baseline=None, **style) if i == 2 else ax.plot(t, y, **style))
                if method not in kept:                                  # left the state set
                    lo, hi = ax.get_ylim()
                    end = y[-1 if i < 2 else -2]
                    ax.plot(t[-1 if i < 2 else -2], min(max(end, lo), hi), marker="x", color=style["color"], ms=5, mew=1.2,
                            clip_on=False, zorder=6)
        finish(fig, axes, p, [r"$\sigma$", r"$d$", *p.labels, p.u_label])
        for ax in axes:
            ax.set(xlim=(0, limit), xticks=ticks)
        save(fig, f"{name}_{family}")


NOTES = dict(cstr=[("first command arrives", (.3, 325.9), (14, -6)), ("one command skipped", (.15, 322.), (22, -4)),
                   ("one command applied twice", (1.05, 303.5), (12, 10))],
             bio=[("no command arrives\nbefore 3.5 h", (2., .3), (62, -48))])


def operation(name, limit, ticks):
    """One run of the proposed controller: hidden signals and their estimates, command, states."""
    p = make_plant(name)
    w = json.loads((RESULTS/f"{name}_1.json").read_text())["weights"]
    case = next(c for c in benchmark_cases(p, 1)["main"] if c.family == "periodic" and c.delay_pattern == "bursts" and c.case == 0)
    run = rollout(Feedback(w), p, [case])[0]
    n = round(limit/p.dt)
    t = np.arange(n+1)*p.dt
    fig, axes = plt.subplots(5, 1, figsize=(3.45, 4.3), sharex=True, gridspec_kw={"height_ratios": [.45, .45, 1, .8, .8]})
    fig.subplots_adjust(top=.985, hspace=.2, left=.165, right=.8, bottom=.085)
    for ax, true, hat, (lo, hi) in zip(axes, (case.modes, case.ages), (run["mode_hat"], run["age_hat"]), ((1, 2), BOUNDS[name])):
        ax.stairs(true[:n], t, baseline=None, label="True", **TRUE)
        ax.stairs(np.r_[np.nan, hat[:n-1]], t, baseline=None, label="Estimate", **ESTIMATE)
        ax.set(yticks=[lo, hi], ylim=(lo-.25, hi+.25))
    unit = lambda v: p.u_star+p.u_span*np.asarray(v)
    axes[2].stairs(unit(run["issued"][1:n+1]), t, baseline=None, label="Issued", color="#2873b8", lw=1., ls=(0, (4, 1.5)))
    axes[2].stairs(unit(run["applied"][:n]), t, baseline=None, label="Applied", color="#00836b", lw=1.3)
    for i in range(2):
        axes[i+3].axhspan(p.x_star[i]-p.band[i], p.x_star[i]+p.band[i], fc="#e3e3e3", label="Band")
        axes[i+3].plot(t, run["x"][:n+1, i], color="#00836b", lw=1.3, label="State")
    for ax, label in zip(axes, [r"$\sigma$", r"$d$", p.u_label, *p.labels]):
        for k in np.flatnonzero(np.diff(case.modes[:n]))+1:
            ax.axvline(k*p.dt, color="#8a8a8a", lw=.7, ls=":")
        ax.set(xlim=(0, limit), xticks=ticks)
        ax.tick_params(length=2)
        ax.set_ylabel(label)
        ax.grid(False)
    for ax in (axes[0], axes[2], axes[3]):
        ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.08), frameon=False, handlelength=1.5, handletextpad=.4, borderaxespad=0)
    for text, xy, offset in NOTES[name]:
        axes[2].annotate(text, xy=xy, xytext=offset, textcoords="offset points", fontsize=7, ha="left",
                         arrowprops=dict(arrowstyle="-|>", lw=.6, color="#444444", shrinkA=0, shrinkB=1, mutation_scale=6))
    axes[-1].set_xlabel(f"Time ({p.time_unit})", labelpad=1)
    fig.align_ylabels(axes)
    save(fig, f"{name}_operation")
    k = np.arange(min(n, 30))
    print(name, "settling", run["settling"])
    print(pd.DataFrame(dict(t=k*p.dt, mode=case.modes[k], age=case.ages[k], mode_hat=np.r_[0, run["mode_hat"]][k], age_hat=np.r_[0, run["age_hat"]][k],
                            issued=unit(run["issued"][k+1]), applied=unit(run["applied"][k]), x1=run["x"][k, 0], x2=run["x"][k, 1])).round(3).to_string())


def learning_curves():
    data = pd.read_csv(RESULTS/"learning_curves.csv")
    data["settled"] = 100*data.settled/data.runs
    data["steps"] = data.steps+data.selection         # all simulated transitions, including policy selection
    for name in BOUNDS:
        for key, label in (("settled", "Settled tests (%)"), ("mean_cost", "Average cost")):
            fig, ax = plt.subplots(figsize=(1.76, 1.55))
            fig.subplots_adjust(left=.24, right=.9, top=.96, bottom=.23)
            for method in METHODS:
                g = data[(data.plant == name) & (data.controller == method)]
                if g.empty:
                    continue
                g = g.assign(check=g.groupby("seed").cumcount()).groupby("check").agg(
                    steps=("steps", "mean"), mid=(key, "mean"), low=(key, "min"), high=(key, "max"))
                ax.plot(g.steps/1000, g.mid, **line(method))
                ax.fill_between(g.steps/1000, g.low, g.high, color=line(method)["color"], alpha=.08, lw=0)
            ax.set_xscale("log")
            ax.set(xlim=(20, 1200), xticks=[20, 100, 1000], xticklabels=["20", "100", "1000"],
                   ylim=(-3, 103) if key == "settled" else (0, 9))
            ax.set_xticks([30, 40, 50, 60, 70, 80, 90, 200, 300, 400, 500, 600, 700, 800, 900], minor=True)
            ax.tick_params(which="minor", length=1.2, labelbottom=False)
            ax.set_xlabel(r"Transitions ($\times10^3$)", labelpad=1)
            ax.set_ylabel(label, labelpad=1)
            ax.tick_params(length=2)
            save(fig, f"learning_{name}_{key}")


def noise_curves():
    data = pd.read_csv(RESULTS/"noise.csv")
    g = data.groupby(["plant", "controller", "noise"]).agg(settled=("settled", "sum"), runs=("runs", "sum"),
                                                           violations=("violations", "sum")).reset_index()
    for name in BOUNDS:
        for key, label in (("settled", "Settled tests (%)"), ("violations", "Violations (%)")):
            fig, ax = plt.subplots(figsize=(1.76, 1.55))
            fig.subplots_adjust(left=.24, right=.95, top=.96, bottom=.23)
            for method in METHODS:
                h = g[(g.plant == name) & (g.controller == method)]
                ax.plot(1000*h.noise, 100*h[key]/h.runs, marker=".", ms=4, **line(method))
            ax.set(xticks=[0, 2, 5, 10], ylim=(-3, 103))
            ax.set_xlabel(r"Noise level $s_w$ ($\times10^{-3}$)", labelpad=1)
            ax.set_ylabel(label, labelpad=1)
            ax.tick_params(length=2)
            save(fig, f"noise_{name}_{key}")


# ------------------------------------------------------------------------------- tables
def write(name, columns, head, rows):
    text = "\n".join([rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}\toprule", *head, r"\midrule", *rows, r"\bottomrule\end{tabular}", ""])
    (RESULTS/f"{name}.tex").write_text(text, encoding="utf8")


def number(value, digits):
    return "---" if pd.isna(value) else f"{value:.{digits}f}"


def comparison_tables():
    """One table per process with the main tests, and one table with the joint changes."""
    data = pd.read_csv(RESULTS/"comparison.csv")
    def cells(name, method, cohort):
        r = data[(data.plant == name) & (data.controller == method) & (data.cohort == cohort)].iloc[0]
        return f"{method} & {r.settled} & {r.violations} & {r.mean_cost:.3f} & {number(r.median_settling, 2)}\\\\"
    for name in BOUNDS:
        unit = make_plant(name).time_unit
        write(f"{name}_main", "lrrrr", [rf"Controller & Settled & Violations & Cost & $t_s$ ({unit})\\"], [cells(name, m, "main") for m in METHODS])
    rows = []
    for name in BOUNDS:
        rows += [f"{'' if i else PLANTS[name]} & "+cells(name, m, "main") for i, m in enumerate(METHODS)]+([r"\midrule"] if name == "cstr" else [])
    write("main", "llrrrr", [r"Process & Controller & Settled & Violations & Cost & $t_s$\\"], rows)
    rows = []
    for name in BOUNDS:
        rows += [f"{'' if i else PLANTS[name]} & "+cells(name, m, "joint") for i, m in enumerate(METHODS)]+([r"\midrule"] if name == "cstr" else [])
    write("joint", "llrrrr", [r"Process & Controller & Settled & Violations & Cost & $t_s$\\"], rows)


def pattern_table():
    data, rows = pd.read_csv(RESULTS/"episodes.csv"), []
    data = data[data.cohort == "main"]
    for name in BOUNDS:
        for i, method in enumerate(METHODS):
            g, cells = data[(data.plant == name) & (data.controller == method)], []
            for key, values, n in (("mode_family", FAMILIES, 60), ("delay_family", ("iid", "bursts", "alternating", "blocks"), 45)):
                for value in values:
                    assert (g[key] == value).sum() == n
                    cells.append(str(int(g[g[key] == value].settled.sum())))
            rows.append(f"{'' if i else PLANTS[name]} & {method} & "+" & ".join(cells)+r"\\")
        if name == "cstr":
            rows.append(r"\midrule")
    write("patterns", "llrrrrrrr", [r" & & \multicolumn{3}{c}{Switching signal (60 tests each)} & \multicolumn{4}{c}{Delay pattern (45 tests each)}\\",
          r"\cmidrule(lr){3-5}\cmidrule(l){6-9}",
          r"Process & Controller & Periodic & ADT & Arbitrary & Random & Held & Alternating & Blocks\\"], rows)


def component_table():
    data, rows = pd.read_csv(RESULTS/"components.csv"), []
    short = {"Full controller": "Full controller", "Latest mode only": r"Latest mode only ($\tau_\sigma=0$)",
             "Uniform age weights": r"Uniform age weights ($\tau_d=0$)", "No state prediction": "Error only, no prediction",
             "Error and register, no prediction": "Error and register, no prediction",
             "No certified layer": "No certified layer", "H = 0": "No nonlinear gain ($H=0$)"}
    for form, g in data.groupby("form", sort=False):
        rows.append(f"{short[form]} & {100*g.settled.sum()/g.runs.sum():.1f} & {100*g.violations.sum()/g.runs.sum():.1f} & "
                    f"{g.mean_cost.mean():.3f} & {g.median_settling.mean():.2f}\\\\")
    write("components", "lrrrr", [r"Version & Settled & Violated & Cost & $t_s$\\", r" & (\%) & (\%) & & (min)\\"], rows)


def heldout_table():
    """Shared held-out bank: mean and range over the three training runs, and the paired difference to SAC."""
    f, rows = pd.read_csv(RESULTS/"heldout.csv"), []
    rng = np.random.default_rng(0)
    keys = ["seed", "mode_family", "delay_family", "case"]
    for name in BOUNDS:
        h = f[f.plant == name]
        sac = h[h.controller == "SAC"].set_index(keys).mean_cost
        for i, method in enumerate(METHODS):
            g = h[h.controller == method]
            per = g.groupby("seed").agg(settled=("settled", "sum"), cost=("mean_cost", "mean"))
            cell = "---"
            if method == "Delay-aware RL":
                d = (g.set_index(keys).mean_cost-sac).dropna().values
                boot = np.percentile([rng.choice(d, len(d)).mean() for _ in range(4000)], [2.5, 97.5])
                cell = f"${d.mean():.3f}$ $[{boot[0]:.3f},{boot[1]:.3f}]$"
            rows.append(f"{'' if i else PLANTS[name]} & {method} & {per.settled.mean():.1f} ({per.settled.min()}--{per.settled.max()}) & "
                        f"{per.cost.mean():.3f} ({per.cost.min():.3f}--{per.cost.max():.3f}) & {cell}\\\\")
        if name == "cstr":
            rows.append(r"\midrule")
    write("heldout", "llrrr", [r"Process & Controller & Settled (of 120) & Cost & Difference to SAC\\"], rows)


def weight_table():
    f = pd.read_csv(RESULTS/"weights.csv")
    g = f.groupby("weight")
    n, rows = g.runs.sum(), []
    for label, values, digits in (("Settled (\\%)", 100*g.settled.sum()/n, 1), ("Violated (\\%)", 100*g.violations.sum()/n, 1),
                                  ("Cost", g.mean_cost.mean(), 3), ("$t_s$ (min)", g.median_settling.mean(), 2)):
        rows.append(label+" & "+" & ".join(f"{v:.{digits}f}" for v in values)+r"\\")
    write("weights", "lrrrrrr", [r"$\lambda$ & "+" & ".join(f"${w:g}$" for w in sorted(f.weight.unique()))+r"\\"], rows)


def certificate_table():
    """Constants of the certified layer (design.json) and its activity in the main tests."""
    design = json.loads((BASE/"design.json").read_text())
    e = pd.read_csv(RESULTS/"episodes.csv")
    e = e[(e.controller == METHODS[-1]) & (e.cohort == "main")]
    col = {}
    for name in BOUNDS:
        d, g = design[name], e[e.plant == name]
        nodes = len(d["nodes"])
        radius = r"$10^{-5}$" if d["radius"] == 1e-5 else f"{d['radius']:g}"
        col[name] = [f"{nodes} / {4*nodes}", f"{d['rate']:g}", f"{d['c_max']:g}", f"{d['kappa']:.5f}", f"{d['gamma']:g}",
                     f"{d['beta']:g}", f"{d['L2']:g}", radius,
                     f"{100*g.filtered.sum()/g.samples.sum():.1f}", f"{100*g.changed.sum()/g.samples.sum():.1f}",
                     f"{int(g.margin.sum())}", f"{int((g.inside > 0).sum())} of {len(g)}"]
    labels = ["Nodes / edges", r"Rate $\zeta$", "Bound $c$", r"Largest gain $\kappa$", r"$\gamma$", r"$\beta$",
              r"$L_{\rm r}$", r"Radius $\varrho$", r"Filtered steps (\%)", r"Clipped commands (\%)",
              "Retained pairs", r"Tests reaching $V\le\varrho$"]
    rows = [f"{l} & {a} & {b}" + r"\\" for l, a, b in zip(labels, col["cstr"], col["bio"])]
    rows.insert(8, r"\midrule")
    write("certificates", "lrr", [r"Quantity & CSTR & Bioreactor\\"], rows)


def learned_table():
    rows = []
    for name in BOUNDS:
        for seed in (1, 2, 3):
            w = json.loads((RESULTS/f"{name}_{seed}.json").read_text())["weights"]
            H = ", ".join(f"{v:.2f}" for v in [w[2], w[3], w[4], *w[7:11]])
            rows.append(f"{PLANTS[name] if seed == 1 else ''} & {seed} & " + r"\(" + f"({w[0]:.3f}, {w[1]:.3f})" + r"\)"
                        + f" & {w[5]:.3f} & {w[6]:.3f} & " + r"\(" + f"({H})" + r"\)" + f" & {w[11]:.3f}" + r"\\")
        if name == "cstr":
            rows.append(r"\midrule")
    write("learned", "lllllll", [r"Process & Run & \(G\) & \(\tau_\sigma\) & \(\tau_d\) & \(H\) & \(\tau_V\)\\"], rows)


def main_part():
    """Figures and tables of the paper."""
    strip("legend", [(m, line(m)) for m in METHODS])
    strip("legend_rl", [(m, line(m)) for m in METHODS if m != "Predictor LQR"])
    responses(pd.read_csv(RESULTS/"trajectories.csv"), "cstr")
    operation("cstr", 4., [0, 1, 2, 3, 4])
    operation("bio", 24., [0, 4, 8, 12, 16, 20, 24])
    learning_curves()
    for make in (comparison_tables, component_table, heldout_table, certificate_table):
        make()


def supplementary_part():
    """Figures and tables of the Supplementary Material."""
    responses(pd.read_csv(RESULTS/"trajectories.csv"), "bio")
    noise_curves()
    for make in (pattern_table, weight_table, learned_table):
        make()


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["main", "supplementary"]
    if "main" in parts:
        main_part()
    if "supplementary" in parts:
        supplementary_part()
