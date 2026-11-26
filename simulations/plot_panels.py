"""Publication panels (one PDF per panel; arranged as (a),(b),... subfigures in LaTeX).

Style (IEEE two-column): no panel titles, short legends above the axes,
dashed grid, switching signal as a step.
  python plot_panels.py   -> figures/*.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_all import NOMINAL  # noqa: E402
from plant_models import SWITCHING, make_plant  # noqa: E402

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.2, "axes.labelsize": 8.2, "legend.fontsize": 6.8,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "axes.linewidth": 0.7,
    "lines.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
COL = {"SAC": "#1f77b4", "PPO": "#ff7f0e", "DDPG": "#2ca02c", "ref": "#000000",
       "open": "#555555", "PPO-unaware": "#9467bd"}
LAB = {"SAC": "SAC", "PPO": "PPO", "DDPG": "DDPG", "ref": "Reference",
       "open": "Open loop", "PPO-unaware": "PPO, no queue"}
LS = {"ref": "--", "PPO-unaware": "-."}
W, H = 2.55, 1.72          # readable at 0.32\textwidth of IEEEtran


def new():
    fig, ax = plt.subplots(figsize=(W, H))
    ax.grid(True, ls="--", lw=0.38, color="0.78", alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
    return fig, ax


def top_legend(ax, ncol):
    ax.legend(loc="upper right", ncol=1 if ncol <= 2 else 2, frameon=True,
              framealpha=0.88, facecolor="white", edgecolor="0.75",
              handlelength=1.5, handletextpad=0.4, columnspacing=0.7, borderpad=0.25)


def save(fig, name):
    fig.tight_layout(pad=0.35)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def load_nominal(plant):
    z = np.load(EVAL / f"{plant}_nominal.npz")
    out = {}
    for k in z.files:
        run, f = k.split("__")
        out.setdefault(run, {})[f] = z[k]
    return out


def tlabel(P):
    return f"Time ({P.time_unit})"


def ylims(plant):
    return {"cstr": [(0.35, 0.85), (335, 360)], "bio": [(0.8, 1.35), (0.7, 2.0)]}[plant]


def switching_panel(plant, kind, D, name):
    P = make_plant(plant)
    r = D[f"{kind}_PPO"]
    fig, ax = new()
    ax.step(r["t"], r["mode"], where="post", color="k", lw=1.25)
    ax.set_ylim(0.7, 2.3); ax.set_yticks([1, 2]); ax.set_xlim(0, P.horizon)
    ax.set_xlabel(tlabel(P)); ax.set_ylabel(r"$\sigma$")
    save(fig, name)


def state_panel(plant, kind, D, i, ctrls, name, ylim=None, labels=None, *, legend=True):
    P = make_plant(plant)
    fig, ax = new()
    ax.axhspan(P.x_star[i] - P.band[i], P.x_star[i] + P.band[i],
               color="#d9ead3", alpha=0.72, lw=0, zorder=0)
    for c in ctrls:
        r = D[f"{kind}_{c}"]
        lw = 1.65 if c == "PPO" else (1.25 if c == "ref" else 1.0)
        alpha = 1.0 if c in ("PPO", "ref") else 0.9
        ax.plot(r["t"], r["x"][:, i], color=COL[c], ls=LS.get(c, "-"), lw=lw,
                alpha=alpha, label=(labels or LAB)[c], zorder=3 if c == "PPO" else 2)
        if c == "PPO":
            ax.plot(r["t"][0], r["x"][0, i], marker="o", ms=3.2, mfc="white",
                    mec=COL[c], mew=0.9, zorder=4)
        if bool(r["failed"]):
            ax.plot(r["t"][-1], r["x"][-1, i], "x", color=COL[c], ms=5, mew=1.2)
    ax.axhline(P.x_star[i], color="0.25", lw=0.85, ls=":", zorder=1)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0, P.horizon)
    ax.set_xlabel(tlabel(P)); ax.set_ylabel(P.labels[i])
    if legend and len(ctrls) > 1:
        top_legend(ax, len(ctrls))
    save(fig, name)


def input_panel(plant, kind, D, ctrls, name, labels=None):
    lab = labels or LAB
    P = make_plant(plant)
    fig, ax = new()
    order = sorted(ctrls, key=lambda c: {"DDPG": 0, "SAC": 1, "PPO-unaware": 2, "PPO": 3}.get(c, 4))
    for c in order:
        r = D[f"{kind}_{c}"]
        ax.stairs(r["u"][1:], r["t"], baseline=None, color=COL[c], ls=LS.get(c, "-"),
                lw=1.45 if c == "PPO" else 1.0, alpha=1.0 if c == "PPO" else 0.9, label=lab[c])
    ax.axhline(P.u_min, color="0.3", lw=0.7, ls=":")
    ax.axhline(P.u_max, color="0.3", lw=0.7, ls=":")
    ax.axhline(P.u_star, color="0.55", lw=0.65, ls=":")
    ax.set_xlim(0, P.horizon)
    ax.set_xlabel(tlabel(P)); ax.set_ylabel(P.u_label)
    h, l = ax.get_legend_handles_labels()
    idx = [l.index(c) for c in [lab[x] for x in ctrls]]
    ax.legend([h[k] for k in idx], [l[k] for k in idx], loc="upper right", ncol=1,
              frameon=True, framealpha=0.88, facecolor="white", edgecolor="0.75",
              handlelength=1.5, handletextpad=0.4, borderpad=0.25)
    save(fig, name)


def fig_main(plant):
    D = load_nominal(plant)
    yl = ylims(plant)
    # closed loop: proposed delay-aware actor against the model-based predictor reference
    main = {"PPO": "Proposed PPO", "ref": "Predictor ref."}
    queue = {"PPO": "With queue", "PPO-unaware": "Without queue"}
    switching_panel(plant, "adt", D, f"{plant}_A_sigma")
    for i in range(2):
        state_panel(plant, "adt", D, i, ["open"], f"{plant}_A_open_x{i+1}")
        state_panel(plant, "adt", D, i, ["PPO", "ref"], f"{plant}_A_rl_x{i+1}", yl[i], main)
    input_panel(plant, "adt", D, ["PPO", "ref"], f"{plant}_A_u", main)
    # Generalisation across switching families: show the proposed implementation
    # against the same analytical reference. Algorithm-to-algorithm comparisons are
    # reported separately in the Monte Carlo and local-diagnostic tables.
    for kind in ("periodic", "arbitrary"):
        switching_panel(plant, kind, D, f"{plant}_B_{kind}_sigma")
        for i in range(2):
            state_panel(plant, kind, D, i, ["PPO", "ref"],
                        f"{plant}_B_{kind}_x{i+1}", yl[i], main)
    for i in range(2):
        state_panel(plant, "adt", D, i, ["PPO", "PPO-unaware"], f"{plant}_C_x{i+1}", yl[i], queue)
    input_panel(plant, "adt", D, ["PPO", "PPO-unaware"], f"{plant}_C_u", queue)


def fig_sweep(plant, panels=("succ", "fail", "cost"), *, legend=True):
    sw = json.loads((EVAL / "sweep.json").read_text())[plant]
    P = make_plant(plant)
    ds = sorted(int(d) for d in sw)
    tau = [d * P.dt for d in ds]
    stats = {}
    for obs in ("aware", "unaware"):
        succ, fail, cost = [], [], []
        for d in ds:
            rows_by_seed = sw[str(d)][obs].values()
            succ.append([np.mean([r["settling"] is not None for r in rows]) for rows in rows_by_seed])
            fail.append([np.mean([r["failed"] for r in rows]) for rows in rows_by_seed])
            cost.append([np.mean([r["cost"] for r in rows]) for rows in rows_by_seed])
        stats[obs] = (np.array(succ), np.array(fail), np.array(cost))
    style = {"aware": (COL["PPO"], "o", "-", "With queue"),
             "unaware": (COL["PPO-unaware"], "s", "-.", "Without queue")}
    for j, (key, ylab, logy) in enumerate([("succ", "Settled fraction", False),
                                           ("fail", "Failure fraction", False),
                                           ("cost", "Mean cost", True)]):
        if key not in panels:
            continue
        fig, ax = new()
        for obs in ("aware", "unaware"):
            c, mk, ls, lab = style[obs]
            arr = stats[obs][j]
            ax.errorbar(tau, arr.mean(1), yerr=arr.std(1), color=c, marker=mk, ms=3, ls=ls,
                        capsize=2, lw=1.0, label=lab)
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel(rf"Delay $\tau$ ({P.time_unit})"); ax.set_ylabel(ylab)
        if legend:
            top_legend(ax, 2)
        save(fig, f"{plant}_C_{key}")
    return stats


def fig_certificate():
    cert = json.loads((ROOT / "certificate" / "constants.json").read_text())
    for plant in NOMINAL:
        P = make_plant(plant)
        C = cert[plant]
        tau = [c["d"] * P.dt for c in C]
        fig, ax = new()
        ax.semilogy(tau, [c["direct"]["Ta_star"] for c in C], "o-", color="k", ms=3, label="Sampled")
        ax.semilogy(tau, [c["analytic"]["Ta_star"] for c in C], "s--", color="0.5", ms=3,
                    label="Closed form")
        ax.axhline(SWITCHING[plant]["Ta"], color=COL["PPO"], ls=":", lw=1.0, label=r"$h_a=12$")
        ax.set_xlabel(rf"Delay $\tau$ ({P.time_unit})"); ax.set_ylabel(r"$h_a^*(d)$ (samples)")
        top_legend(ax, 3)
        save(fig, f"cert_{plant}_Ta")
        z = np.load(EVAL / f"{plant}_lyapunov.npz")
        fig, ax = new()
        ax.semilogy(z["PPO__t"], np.maximum(z["PPO__V"], 1e-9),
                    color=COL["PPO"], lw=1.5, label="Proposed PPO")
        ax.axhline(max(float(z["PPO__V"][-1]), 1e-9), color="0.35", ls=":", lw=0.7,
                   label="Final value")
        ax.set_xlim(0, P.horizon)
        ax.set_xlabel(tlabel(P)); ax.set_ylabel(r"$V_{\sigma_k}(z_k)$")
        top_legend(ax, 2)
        save(fig, f"cert_{plant}_V")


def fig_actor_map():
    """Static input map of the frozen actors near the operating point (Section V, analysis of
    the actors): steady error on all stored samples, empty queue, mode 1, mid-dwell context."""
    from actor_diagnostics import NOM, rest_obs_and_map, ref_gain, static  # noqa: E402
    from rollouts import load_model  # noqa: E402
    panels = [("cstr", 1, 4.0, r"$T-T^\star$ (K)"), ("cstr", 0, 0.05, r"$C_A-C_A^\star$ (mol/L)"),
              ("bio", 1, 0.2, r"$S-S^\star$ (g/L)")]
    for plant, i, rng_, xlab in panels:
        P, d = make_plant(plant), NOM[plant]
        o0, G = rest_obs_and_map(P, d, "aware", 1)
        n = P.n
        e_grid = np.linspace(-rng_, rng_, 81)
        fig, ax = new()
        kref = static(ref_gain(P, d, 1), P, d)
        ax.plot(e_grid, np.clip(P.u_star + kref[i] * e_grid, P.u_min, P.u_max), color="k", ls="--",
                label="Reference")
        for algo in ("SAC", "DDPG", "PPO"):
            for seed in (1, 2, 3):
                m = load_model(plant, algo, "aware", d, seed)
                u = []
                for e in e_grid:
                    sv = np.zeros(G.shape[1])
                    for lag in range(5):
                        sv[lag * n + i] = e
                    o = (o0 + G @ sv).astype(np.float32)
                    u.append(P.u_star + P.u_span * float(m.predict(o, deterministic=True)[0][0]))
                ax.plot(e_grid, u, color=COL[algo], lw=0.9, alpha=0.9, label=algo if seed == 1 else None)
        ax.axhline(P.u_star, color="0.4", lw=0.6, ls=":"); ax.axvline(0, color="0.4", lw=0.6, ls=":")
        ax.set_xlim(-rng_, rng_); ax.set_ylim(P.u_min - 0.03 * P.u_span, P.u_max + 0.03 * P.u_span)
        ax.set_xlabel(xlab); ax.set_ylabel(P.u_label)
        top_legend(ax, 4)
        save(fig, f"diag_{plant}_map_x{i + 1}")


if __name__ == "__main__":
    for p in NOMINAL:
        fig_main(p)
        fig_sweep(p)
    fig_certificate()
    print("figures written to", FIG)
