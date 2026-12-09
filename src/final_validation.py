"""Validation helpers for the final presentation; no test outcomes tune policies."""
from __future__ import annotations

import numpy as np

LAMBDAS = (0.25, 0.5, 0.75, 1.0)
THRESHOLDS = np.round(np.arange(0.02, 0.86, 0.02), 3)


def lambda_ttl(p, b, lam, threshold):
    return np.where(np.asarray(p) >= threshold, lam * b, b / lam)


def choose_policy(p, T, ctx, cost, lambdas=LAMBDAS, thresholds=THRESHOLDS):
    """Jointly choose lambda and threshold on INNER validation sessions only."""
    b = cost.break_even(ctx)
    opt = float(cost.clairvoyant(T, ctx).sum())
    if opt <= 0:
        raise ValueError("Validation optimum must be positive")
    best = None
    for lam in lambdas:
        for threshold in thresholds:
            ratio = float(cost.cost(lambda_ttl(p, b, lam, threshold), T, ctx).sum()) / opt
            candidate = (ratio, -float(lam), float(threshold))
            if best is None or candidate < best:
                best = candidate
    return {"validation_ratio": best[0], "lambda": -best[1], "threshold": best[2]}


class EmpiricalTTL:
    """Per-tool CDF fitted on training data only; shared B,c model.

    'full_timeout' uses c*tau + B*P(T>tau), matching the structure of
    Continuum v7 sections 4.1-4.2. 'actual_hold' uses
    c*E[min(T,tau)] + B*P(T>tau). Both use the exact empirical probabilities
    at a bounded grid of candidate TTLs (not equally weighted quantiles).
    This isolates the objective; it is not a full reproduction of Continuum.
    """

    def __init__(self, max_candidates=128, cap_s=300.0):
        if max_candidates < 2 or cap_s <= 0:
            raise ValueError("Invalid TTL grid")
        self.max_candidates = max_candidates
        self.cap_s = cap_s

    def _summarize(self, sample):
        d = np.sort(np.asarray(sample, dtype=float))
        d = d[np.isfinite(d) & (d >= 0)]
        if not len(d):
            raise ValueError("No valid training durations")
        # Observed durations, subsampled by rank only for the candidate grid.
        eligible = np.unique(d[d <= self.cap_s])
        if len(eligible) > self.max_candidates:
            indices = np.linspace(0, len(eligible)-1, self.max_candidates).astype(int)
            eligible = eligible[indices]
        taus = np.unique(np.r_[0.0, eligible, self.cap_s])
        count = np.searchsorted(d, taus, side="right")
        tail = 1.0 - count / len(d)
        prefix = np.r_[0.0, np.cumsum(d)]
        held = prefix[count] / len(d) + taus * tail
        return taus, tail, held

    def fit(self, tools, durations):
        tools = np.asarray(tools, dtype=str)
        durations = np.asarray(durations, dtype=float)
        self.global_stats = self._summarize(durations)
        self.stats = {}
        for tool in np.unique(tools):
            d = durations[tools == tool]
            if np.any(np.isfinite(d) & (d >= 0)):
                self.stats[tool] = self._summarize(d)
        return self

    def predict(self, tools, ctx, cost, objective):
        if objective not in ("full_timeout", "actual_hold"):
            raise ValueError("Unknown TTL objective")
        tools = np.asarray(tools, dtype=str)
        ctx = np.asarray(ctx, dtype=float)
        result = np.empty(len(ctx))
        for tool in np.unique(tools):
            indices = np.flatnonzero(tools == tool)
            taus, tail, held = self.stats.get(tool, self.global_stats)
            rent = taus if objective == "full_timeout" else held
            for start in range(0, len(indices), 4096):
                ix = indices[start:start+4096]
                expected = cost.c(ctx[ix])[:, None]*rent + cost.B(ctx[ix])[:, None]*tail
                result[ix] = taus[np.argmin(expected, axis=1)]
        return result
