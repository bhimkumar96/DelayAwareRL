"""Results of the Supplementary Material: measurement noise, weight of the paired criterion,
switching signals and delay patterns, joint tests, learned parameters and bioreactor responses.

Run after simulations/run_main.sh:  python supplementary/run_supplementary.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"simulations"))
import unknown_figures
import unknown_study

if __name__ == "__main__":
    unknown_study.noise()
    unknown_study.weights_study()
    unknown_figures.supplementary_part()
