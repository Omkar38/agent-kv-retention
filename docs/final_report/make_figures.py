"""Reconstruct report Figures 2 and 3 from committed results, not a new experiment.

Usage: python3 docs/final_report/make_figures.py . docs/final_report/figures
Original typesetting source was not available; visual styling may differ.
"""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json


def comparisons(root, out):
    d = pd.read_csv(root / "results/final_validation/paired_bootstrap.csv")
    baselines = ["break_even", "week4_base", "continuum_actual_hold"]
    labels = ["Break-even TTL", "Week-4 features only", "Actual-hold empirical TTL"]
    fig, ax = plt.subplots(figsize=(7.1, 2.6), layout="constrained")
    for mode, offset, marker in [("fixed", -.13, "o"), ("proportional", .13, "s")]:
        sub = d[d.c_mode.eq(mode)].set_index("baseline").loc[baselines]
        point = sub.point.to_numpy()
        ax.errorbar(point, np.arange(len(labels)) + offset,
                    xerr=[point-sub.ci_low.to_numpy(), sub.ci_high.to_numpy()-point],
                    fmt=marker, capsize=3, label=mode + " c")
    ax.axvline(0, color="black", linestyle="--", linewidth=.8)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Baseline normalized cost minus history policy normalized cost")
    ax.legend(loc="lower right")
    fig.savefig(out / "fig2_bootstrap.pdf")
    plt.close(fig)


def hardware(root, out):
    base = root / "results/calibration"
    runs = [("Llama-3.1-8B", "week9_llama31_8b_2470268"),
            ("Qwen2.5-7B", "week9_a100_2468998")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.3, 3), layout="constrained")
    for name, folder in runs:
        raw = pd.read_csv(base / folder / "prefill_measurements.csv")
        g = raw.groupby("context_tokens").prefill_tokens_per_s.agg(["median","min","max"])
        ax.errorbar(g.index, g["median"], yerr=[g["median"]-g["min"], g["max"]-g["median"]],
                    marker="o", capsize=3, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Prefill throughput (tokens/s)")
    ax.legend(fontsize=8)
    data = json.loads((base / runs[0][1] / "prefill_scaling_fit.json").read_text())
    f = data["fit"]
    n = np.geomspace(min(f["fitted_contexts"]), 262144, 240)
    t = f["const_s"] + f["linear_s_per_token"]*n + f["quadratic_s_per_token2"]*n*n
    measured = n <= data["measured_max_context"]
    bx.plot(n[measured], t[measured], label="Quadratic fit")
    # Join measured and extrapolated line at the last measured point.
    k = max(0, np.count_nonzero(measured)-1)
    bx.plot(n[k:], t[k:], "--", color=bx.lines[0].get_color())
    bx.plot(n, n/data["flat_median_tokens_per_s"], "--", label="Flat median rate")
    bx.scatter(f["fitted_contexts"], f["median_times_s"], color="black", s=14, label="Measured")
    bx.axvspan(data["measured_max_context"], n[-1], alpha=.12, color="gray")
    bx.set_xscale("log", base=2)
    bx.set_yscale("log")
    bx.set_xlabel("Context length (tokens)")
    bx.set_ylabel("Prefill time (s)")
    bx.legend(fontsize=8)
    fig.savefig(out / "fig3_prefill.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("."))
    p.add_argument("output", type=Path, nargs="?", default=Path("docs/final_report/figures"))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    comparisons(a.root, a.output)
    hardware(a.root, a.output)
