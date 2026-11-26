"""Regenerate the figure PDFs used by Manuscript.tex after evaluate_policies.py."""

import response_figures as response
import plot_panels as ablation


def main():
    response.configure()
    actors = ["PPO", "PPO-unaware"]
    labels = {"PPO": "With queue", "PPO-unaware": "Without queue"}
    for plant in ("cstr", "bio"):
        response.nominal_figure(plant, save_png=False)
        nominal = ablation.load_nominal(plant)
        ablation.state_panel(plant, "adt", nominal, 1, actors,
                             f"{plant}_C_x2", labels=labels, legend=False)
        ablation.input_panel(plant, "adt", nominal, actors,
                             f"{plant}_C_u", labels=labels)
        ablation.fig_sweep(plant, panels=("cost",), legend=False)
    response.five_ic_figure("cstr", save_png=False)


if __name__ == "__main__":
    main()
