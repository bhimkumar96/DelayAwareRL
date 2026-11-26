"""Conference-style application figures for the delayed journal study.

The script uses the frozen actors and the delayed switched environments of the
journal paper.  It does not use the numerical data from the earlier no-delay
conference paper.

Outputs
-------
figures/{cstr,bio}_all_switching.pdf
    Nominal initial condition: SAC, PPO, DDPG and predictor reference under
    periodic, ADT and arbitrary switching.
figures/{cstr,bio}_five_ic.pdf
    Individual trajectories for the same controllers over five initial conditions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rollouts import ModelController, RLController, load_model, rollout  # noqa: E402
from plant_models import make_plant, make_signal  # noqa: E402

EVAL = ROOT / "eval"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

KINDS = ("periodic", "adt", "arbitrary")
TITLES = {"periodic": "Periodic", "adt": "ADT", "arbitrary": "Arbitrary"}
CONTROLLERS = ("SAC", "PPO", "DDPG", "ref")
LABEL = {"SAC": "SAC", "PPO": "PPO", "DDPG": "DDPG", "ref": "Predictor ref."}
COLOR = {"SAC": "#0072B2", "PPO": "#E69F00", "DDPG": "#009E73", "ref": "#202020"}
STYLE = {"SAC": "-", "PPO": "-", "DDPG": "-", "ref": "--"}
NOMINAL_D = {"cstr": 3, "bio": 8}
MODEL_SELECTION = {
    # Chosen on the fixed held-out cohort in compare_checkpoints.py, never on the
    # switching signals plotted by this script.
    "cstr": {"SAC": (2, "long"), "PPO": (1, ""), "DDPG": (2, "long")},
    "bio": {"SAC": (2, ""), "PPO": (1, ""), "DDPG": (1, "")},
}

ICS = {
    # Local regulation starts for which all four frozen controllers complete
    # the horizon under the three shared switching signals used below.
    "cstr": np.array([[0.45, 338.0], [0.45, 342.0], [0.50, 340.0],
                      [0.50, 342.0], [0.55, 342.0]]),
    "bio": np.array([[0.75, 1.10], [0.875, 1.30], [1.00, 1.50],
                     [1.125, 1.70], [1.25, 1.90]]),
}


def configure() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })


def finish_axes(ax, grid=True):
    if grid:
        ax.grid(True, color="0.86", ls="--", lw=0.55)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)


def regulation_band(ax, center, half_width):
    ax.axhspan(center - half_width, center + half_width,
               color="#8BCB88", alpha=0.22, lw=0, zorder=0)
    ax.axhline(center, color="0.25", ls=":", lw=0.8, zorder=1)


def input_bounds(ax, plant):
    ax.axhline(plant.u_min, color="0.3", ls=":", lw=0.7, zorder=6)
    ax.axhline(plant.u_max, color="0.3", ls=":", lw=0.7, zorder=6)


def label_panels(axes):
    for i, ax in enumerate(axes.flat):
        ax.text(0.99, 1.025, f"({chr(ord('a') + i)})",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7)


def nominal_figure(plant: str, save_png: bool = True):
    P = make_plant(plant)
    D = np.load(EVAL / f"{plant}_nominal.npz")
    ctrls = controllers(plant)
    fig, axes = plt.subplots(4, 3, figsize=(7.15, 6.75), sharex="col")

    for col, kind in enumerate(KINDS):
        axes[0, col].set_title(TITLES[kind])
        sig = D[f"{kind}_PPO__signal"][:P.N + 1]
        t_sig = np.arange(len(sig)) * P.dt
        axes[0, col].step(t_sig, sig, where="post", color="black", lw=1.15)
        axes[0, col].set_yticks([1, 2])
        axes[0, col].set_ylim(0.75, 2.25)
        finish_axes(axes[0, col], grid=False)

        for row in (1, 2):
            regulation_band(axes[row, col], P.x_star[row - 1], P.band[row - 1])
        regulation_band(axes[3, col], P.u_star, 0.0)
        input_bounds(axes[3, col], P)

        for name in CONTROLLERS:
            run = rollout(P, NOMINAL_D[plant], "aware", ctrls[name], sig,
                          P.nominal_ic, np.zeros(NOMINAL_D[plant]))
            t, x, u = run["t"], run["x"], run["u"]
            kw = dict(color=COLOR[name], ls=STYLE[name],
                      lw=1.45 if name == "PPO" else 1.05,
                      label=LABEL[name])
            axes[1, col].plot(t, x[:, 0], **kw)
            axes[2, col].plot(t, x[:, 1], **kw)
            # The first entry is the pre-episode input. Entry k+1 is issued at t[k].
            axes[3, col].stairs(u[1:], t, baseline=None, **kw)

        for row in (1, 2, 3):
            finish_axes(axes[row, col])
        axes[3, col].set_xlabel(f"Time ({P.time_unit})")
        axes[3, col].set_xlim(0, P.horizon)

    label_panels(axes)
    axes[0, 0].set_ylabel(r"Mode $\sigma$")
    axes[1, 0].set_ylabel(P.labels[0])
    axes[2, 0].set_ylabel(P.labels[1])
    axes[3, 0].set_ylabel(P.u_label)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=4, frameon=True, framealpha=0.95, edgecolor="0.65")
    fig.subplots_adjust(left=0.095, right=0.992, bottom=0.075, top=0.935,
                        hspace=0.17, wspace=0.22)
    fig.savefig(OUT / f"{plant}_all_switching.pdf", bbox_inches="tight")
    if save_png:
        fig.savefig(OUT / f"{plant}_all_switching.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def controllers(plant: str):
    P = make_plant(plant)
    d = NOMINAL_D[plant]
    def actor(name):
        seed, tag = MODEL_SELECTION[plant][name]
        return RLController(load_model(plant, name, "aware", d, seed, tag=tag))
    return {
        "SAC": actor("SAC"),
        "PPO": actor("PPO"),
        "DDPG": actor("DDPG"),
        "ref": ModelController(P, d, "ref"),
    }


def padded(r, field: str, n: int, width: int | None = None):
    shape = (n,) if width is None else (n, width)
    out = np.full(shape, np.nan)
    v = np.asarray(r[field])
    out[:len(v)] = v
    return out


def five_ic_figure(plant: str, save_png: bool = True):
    P = make_plant(plant)
    d = NOMINAL_D[plant]
    ctrls = controllers(plant)
    fig, axes = plt.subplots(4, 3, figsize=(7.15, 6.75), sharex="col")
    saved = {}

    for col, kind in enumerate(KINDS):
        rng = np.random.default_rng(9101 + col + (100 if plant == "bio" else 0))
        sig = make_signal(kind, P, rng)
        time = np.arange(P.N + 1) * P.dt
        saved[f"{kind}_signal"] = sig
        axes[0, col].set_title(TITLES[kind])
        axes[0, col].step(time, sig[:P.N + 1], where="post", color="black", lw=1.15)
        axes[0, col].set_yticks([1, 2])
        axes[0, col].set_ylim(0.75, 2.25)
        finish_axes(axes[0, col], grid=False)

        for row in (1, 2):
            regulation_band(axes[row, col], P.x_star[row - 1], P.band[row - 1])
            axes[row, col].scatter(np.zeros(len(ICS[plant])), ICS[plant][:, row - 1],
                                   marker="o", s=9, facecolor="white",
                                   edgecolor="0.15", lw=0.55, zorder=5)
        regulation_band(axes[3, col], P.u_star, 0.0)
        input_bounds(axes[3, col], P)

        for name, ctrl in ctrls.items():
            runs = [rollout(P, d, "aware", ctrl, sig, x0) for x0 in ICS[plant]]
            xs = np.stack([padded(r, "x", P.N + 1, P.n) for r in runs])
            us = np.stack([padded(r, "u", P.N + 1) for r in runs])
            saved[f"{kind}_{name}_x"] = xs
            saved[f"{kind}_{name}_u"] = us
            saved[f"{kind}_{name}_failed"] = np.array([r["failed"] for r in runs])

            for r in runs:
                kw = dict(color=COLOR[name], ls=STYLE[name], lw=0.6, alpha=0.65)
                for row in (1, 2):
                    axes[row, col].plot(r["t"], r["x"][:, row - 1], **kw)
                input_style = kw | {"alpha": 0.35 if name == "DDPG" else 0.7,
                                    "zorder": 2 if name == "DDPG" else 3}
                axes[3, col].stairs(r["u"][1:], r["t"], baseline=None, **input_style)

            for r in runs:
                if r["failed"]:
                    for row in (1, 2):
                        axes[row, col].plot(r["t"][-1], r["x"][-1, row - 1],
                                            marker="x", ms=4.0, mew=0.9,
                                            color=COLOR[name], ls="none")

        for row in (1, 2, 3):
            finish_axes(axes[row, col])
        axes[3, col].set_xlabel(f"Time ({P.time_unit})")
        axes[3, col].set_xlim(0, P.horizon)

    saved["initial_conditions"] = ICS[plant]
    saved["time"] = time
    np.savez_compressed(EVAL / f"{plant}_five_ic.npz", **saved)
    label_panels(axes)
    axes[0, 0].set_ylabel(r"Mode $\sigma$")
    axes[1, 0].set_ylabel(P.labels[0])
    axes[2, 0].set_ylabel(P.labels[1])
    axes[3, 0].set_ylabel(P.u_label)
    handles = [plt.Line2D([], [], color=COLOR[name], ls=STYLE[name])
               for name in CONTROLLERS]
    fig.legend(handles, [LABEL[name] for name in CONTROLLERS],
               loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=4, frameon=True, framealpha=0.95, edgecolor="0.65")
    fig.subplots_adjust(left=0.095, right=0.992, bottom=0.075, top=0.935,
                        hspace=0.17, wspace=0.22)
    fig.savefig(OUT / f"{plant}_five_ic.pdf", bbox_inches="tight")
    if save_png:
        fig.savefig(OUT / f"{plant}_five_ic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    configure()
    for plant in ("cstr", "bio"):
        nominal_figure(plant)
        five_ic_figure(plant)
        print(f"saved {plant} comparison and five-IC figures in {OUT}")


if __name__ == "__main__":
    main()
