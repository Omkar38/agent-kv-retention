"""Fit prefill time vs context length, then project B beyond the measured range.

Motivation: a single median tok/s rate implies prefill time is LINEAR in
context length. That holds while attention is a small share of the work, and
breaks once it is not -- attention is quadratic in sequence length. Measured on
an A100 with Llama-3.1-8B, the quadratic term is ~7% of prefill time at 4K
tokens and ~57% at 64K, so a flat rate increasingly understates B as context
grows.

This script fits

    t(n) = c + a*n + b*n^2

(constant launch overhead, linear projection/MLP work, quadratic attention)
and reports what the flat-rate assumption would have predicted at the same
context lengths, so the size of the error is explicit rather than implied.

It does not replace experiments/calibrate_costs.py. That tool deliberately
reports a measured median rate; this one quantifies when extrapolating that
rate stops being defensible.

Usage:
    python3 -m experiments.fit_prefill_scaling \
      --measurements results/calibration/<run>/prefill_measurements.csv \
      --project-contexts 122065,236575 \
      --out-dir results/calibration/<run>
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ("context_tokens", "prefill_time_s")
MIN_DISTINCT_CONTEXTS = 3


def parse_contexts(text: str) -> list[int]:
    out = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not out or any(v <= 0 for v in out):
        raise ValueError("projection contexts must be positive integers")
    return out


def load(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = set(REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    for col in REQUIRED:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=list(REQUIRED))
    if (frame["context_tokens"] <= 0).any() or (frame["prefill_time_s"] <= 0).any():
        raise ValueError("context_tokens and prefill_time_s must be positive")
    distinct = frame["context_tokens"].nunique()
    if distinct < MIN_DISTINCT_CONTEXTS:
        raise ValueError(
            f"need at least {MIN_DISTINCT_CONTEXTS} distinct context lengths to "
            f"separate linear from quadratic scaling; got {distinct}"
        )
    return frame


def fit(frame: pd.DataFrame) -> dict:
    """Least-squares fit of t = c + a*n + b*n^2 on per-context median times."""
    med = frame.groupby("context_tokens")["prefill_time_s"].median().sort_index()
    n = med.index.to_numpy(dtype=float)
    t = med.to_numpy(dtype=float)
    design = np.vstack([np.ones_like(n), n, n**2]).T
    coef, *_ = np.linalg.lstsq(design, t, rcond=None)
    pred = design @ coef
    resid_rel = np.abs(pred - t) / t
    ss_res = float(np.sum((t - pred) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    return {
        "const_s": float(coef[0]),
        "linear_s_per_token": float(coef[1]),
        "quadratic_s_per_token2": float(coef[2]),
        "r_squared": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "max_relative_residual": float(resid_rel.max()),
        "fitted_contexts": [int(v) for v in n],
        "median_times_s": [float(v) for v in t],
    }


def predict(f: dict, n: float) -> float:
    return f["const_s"] + f["linear_s_per_token"] * n + f["quadratic_s_per_token2"] * n * n


def quadratic_share(f: dict, n: float) -> float:
    total = predict(f, n)
    return f["quadratic_s_per_token2"] * n * n / total if total > 0 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements", type=Path, required=True)
    p.add_argument("--project-contexts", default="122065,236575")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    frame = load(args.measurements)
    f = fit(frame)
    flat_rate = float(statistics.median(
        frame["context_tokens"] / frame["prefill_time_s"]
    ))

    targets = sorted(set(f["fitted_contexts"]) | set(parse_contexts(args.project_contexts)))
    measured_max = max(f["fitted_contexts"])

    records = []
    for n in targets:
        fitted = predict(f, n)
        flat = n / flat_rate
        records.append({
            "context_tokens": n,
            "extrapolated": n > measured_max,
            "B_s_flat_rate": flat,
            "B_s_quadratic_fit": fitted,
            "flat_rate_understates_by": fitted / flat if flat > 0 else float("nan"),
            "quadratic_share_of_time": quadratic_share(f, n),
        })
    out = pd.DataFrame.from_records(records)

    print(f"fit: t = {f['const_s']:.4e} + {f['linear_s_per_token']:.4e}*n "
          f"+ {f['quadratic_s_per_token2']:.4e}*n^2")
    print(f"R^2 = {f['r_squared']:.6f}   max relative residual = "
          f"{100 * f['max_relative_residual']:.2f}%")
    print(f"flat median rate = {flat_rate:,.0f} tok/s   measured to n = {measured_max:,}\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.to_string(index=False))

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out_dir / "prefill_scaling_projection.csv", index=False)
        payload = {
            "fit": f,
            "flat_median_tokens_per_s": flat_rate,
            "measured_max_context": measured_max,
            "model": "t(n) = c + a*n + b*n^2; b captures quadratic attention cost",
            "caveat": (
                "Projections past measured_max_context are extrapolation. The "
                "quadratic form is motivated by attention cost, not validated "
                "beyond the measured range, and ignores paging/offload effects "
                "and any kernel switching at longer sequences."
            ),
        }
        (args.out_dir / "prefill_scaling_fit.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        print(f"\nWrote prefill_scaling_projection.csv and prefill_scaling_fit.json "
              f"to {args.out_dir}")


if __name__ == "__main__":
    main()
