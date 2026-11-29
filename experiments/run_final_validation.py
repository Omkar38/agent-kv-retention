"""Presentation validation: grouped outer folds, disjoint inner tuning sessions.

Writes NEW CSVs, leaving historical results untouched. No outer test label is
used to choose lambda, threshold, or the fitted empirical TTL distribution.
Run from repository root: python3 -m experiments.run_final_validation
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score

from experiments.run_classifier import feature_frame
from experiments.run_features import fit_calibrated
from experiments.run_feature_cv import bootstrap_difference
from src.costs import CostModel
from src.features import build_history_features, feature_sets
from src.final_validation import EmpiricalTTL, choose_policy, lambda_ttl

OUT = Path("results/final_validation")
SEED = 560


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pool = pd.concat([feature_frame(s) for s in ("train", "val", "test")],
                     ignore_index=True)
    summary, folds, intervals = [], [], []
    for mode in ("fixed", "proportional"):
        cost = CostModel(c_mode=mode)
        frame = build_history_features(
            pool, np.asarray(cost.break_even(pool.context_tokens.to_numpy()))
        ).reset_index(drop=True)
        T = frame.pause_s.to_numpy(dtype=float)
        ctx = frame.context_tokens.to_numpy(dtype=float)
        b = cost.break_even(ctx)
        y = (T >= b).astype(int)
        groups = frame.session_id.to_numpy()
        tools = (frame.provider.astype(str) + "|" +
                 frame.tool_signature.astype(str)).to_numpy()
        opt = cost.clairvoyant(T, ctx)
        predictions = {name: np.full(len(frame), np.nan) for name in ("week4_base", "plus_history")}
        costs = {name: np.full(len(frame), np.nan) for name in
                 ("week4_base", "plus_history", "continuum_full_timeout", "continuum_actual_hold")}
        costs["break_even"] = cost.cost(b, T, ctx)
        for fold, (train, test) in enumerate(GroupKFold(5).split(frame, y, groups), 1):
            sessions = np.unique(groups[train])
            held = rng.choice(sessions, max(1, int(len(sessions)*0.2)), replace=False)
            mask = np.isin(groups[train], held)
            fit, tune = train[~mask], train[mask]
            assert not set(groups[fit]) & set(groups[tune])
            assert not set(groups[train]) & set(groups[test])
            baseline = EmpiricalTTL().fit(tools[train], T[train])
            for objective in ("full_timeout", "actual_hold"):
                ttl = baseline.predict(tools[test], ctx[test], cost, objective)
                costs["continuum_"+objective][test] = cost.cost(ttl, T[test], ctx[test])
            for name in predictions:
                columns = feature_sets()[name]
                model = fit_calibrated(frame.iloc[fit], y[fit], columns, seed=SEED+fold)
                p_tune = model.predict_proba(frame.iloc[tune][columns])[:, 1]
                chosen = choose_policy(p_tune, T[tune], ctx[tune], cost)
                p = model.predict_proba(frame.iloc[test][columns])[:, 1]
                predictions[name][test] = p
                ttl = lambda_ttl(p, b[test], chosen["lambda"], chosen["threshold"])
                costs[name][test] = cost.cost(ttl, T[test], ctx[test])
                folds.append(dict(c_mode=mode, fold=fold, feature_set=name,
                                  n_fit_sessions=len(np.unique(groups[fit])),
                                  n_tune_sessions=len(np.unique(groups[tune])),
                                  n_test_sessions=len(np.unique(groups[test])), **chosen))
            print(mode, "fold", fold, "complete", flush=True)
        for name, values in costs.items():
            assert np.isfinite(values).all(), name
            summary.append(dict(c_mode=mode, policy=name,
                                total_ratio=float(values.sum()/opt.sum()),
                                relative_gain_vs_break_even=float(1-values.sum()/costs["break_even"].sum()),
                                average_precision=float(average_precision_score(y, predictions[name]))
                                if name in predictions else np.nan,
                                n_pauses=len(frame), n_sessions=len(np.unique(groups))))
        for baseline in ("break_even", "week4_base", "continuum_full_timeout", "continuum_actual_hold"):
            stat = bootstrap_difference(groups, costs[baseline], costs["plus_history"], opt, rng)
            intervals.append(dict(c_mode=mode, baseline=baseline, **stat))
    pd.DataFrame(summary).to_csv(OUT/"summary.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT/"fold_selection.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUT/"paired_bootstrap.csv", index=False)
    (OUT/"manifest.json").write_text(json.dumps({
        "commit": subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
        "seed": SEED, "outer_folds": 5, "inner_tune_fraction": 0.2,
        "note": "Per-pause model costs; uncalibrated; baseline objective ablation not full Continuum reproduction. Bootstrap conditional on fitted folds."
    }, indent=2))


if __name__ == "__main__":
    main()
