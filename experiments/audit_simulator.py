"""Independent audit of the historical simulator (report §9).

Reconstructed after the report was written; not the authors' original audit.
It instruments the existing code without changing decisions or historical CSVs.
The definitions and configuration are explicit so new results can be compared
with, but must not be represented as, the report's original audit numbers.

Run from the repository root after bash week4/run_week4.sh:
    python3 -m experiments.audit_simulator
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

from src.costs import CostModel
from src.data import load_evaluation_frame
from src.policies import always_retain, make_break_even_ttl
from src.sim import Simulator, replicate_sessions


class AuditSimulator(Simulator):
    def __init__(self, *args, **kwargs):
        self.forced = self.unnecessary = self.decoding_victims = 0
        self.misses = self.queued_misses = 0
        self.wait_s = 0.0
        self.decode_windows = {}
        self.admission = None
        super().__init__(*args, **kwargs)

    def _admit(self, s, tokens, now):
        # Retaining an already resident cache requires only the net growth.
        delta = tokens - s.context_tokens if s.resident else tokens
        previous = self.admission
        self.admission = (delta, now)
        try:
            return super()._admit(s, tokens, now)
        finally:
            self.admission = previous

    def _release(self, s):
        # The historical _admit calls _release only for forced victims.
        if self.admission is not None and s.resident:
            delta, now = self.admission
            self.forced += 1
            if self.used_tokens + delta <= self.budget + 1e-9:
                self.unnecessary += 1
            start, end = self.decode_windows.get(s.session_id, (0, 0))
            if start <= now < end:
                self.decoding_victims += 1
        return super()._release(s)

    def _begin_pause(self, s, now):
        self.decode_windows.pop(s.session_id, None)
        return super()._begin_pause(s, now)

    def _resume(self, s, now):
        # On a miss, the legacy loop mutates residency during this event even
        # though it passes a future admission timestamp to _admit.
        ready = now
        if not s.resident:
            self.misses += 1
            wait = max(0.0, self.gpu_free_at - now)
            self.wait_s += wait
            self.queued_misses += int(wait > 0)
            ctx = float(s.pauses.iloc[s.cursor]["context_tokens"])
            ready += wait + ctx / self.cost.prefill_tokens_per_s
        has_next = s.cursor + 1 < len(s.pauses)
        result = super()._resume(s, now)
        if has_next:
            self.decode_windows[s.session_id] = (ready, ready + self.decode_s)
        return result

    def audit(self):
        def fraction(n, d):
            return n / d if d else None
        return {
            "forced_evictions": self.forced,
            "unnecessary_forced_evictions": self.unnecessary,
            "unnecessary_fraction": fraction(self.unnecessary, self.forced),
            "misses": self.misses,
            "queued_misses": self.queued_misses,
            "queued_miss_fraction": fraction(self.queued_misses, self.misses),
            "mean_wait_per_miss_s": fraction(self.wait_s, self.misses),
            "mean_wait_per_queued_miss_s": fraction(self.wait_s, self.queued_misses),
            "decoding_forced_evictions": self.decoding_victims,
            "decoding_victim_fraction": fraction(self.decoding_victims, self.forced),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budget", type=int, default=600_000)
    p.add_argument("--arrival-scale", type=float, default=2000.0)
    p.add_argument("--replicas", type=int, nargs="+", default=[1, 8])
    p.add_argument("--out-dir", type=Path, default=Path("results/simulator_audit_reconstructed"))
    a = p.parse_args()
    frame = load_evaluation_frame(model="hgb_q50")
    cost = CostModel(c_mode="fixed")
    rows = []
    for replicas in a.replicas:
        replay = replicate_sessions(frame, replicas)
        for name, policy in [("always_retain_lru", always_retain),
                             ("break_even_ttl", make_break_even_ttl(cost))]:
            sim = AuditSimulator(replay, policy, cost,
                                 kv_budget_tokens=a.budget,
                                 arrival_scale=a.arrival_scale)
            metrics = sim.run()
            rows.append(dict(policy=name, replicas=replicas, budget_tokens=a.budget,
                             arrival_scale=a.arrival_scale, **sim.audit(), **metrics))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out_dir / "audit.csv", index=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (a.out_dir / "manifest.json").write_text(json.dumps({
        "commit": commit, "budget": a.budget, "arrival_scale": a.arrival_scale,
        "replicas": a.replicas, "predictor": "hgb_q50",
        "note": "Independent reconstructed instrumentation, not original report audit. "
                "S3 uses logical decoding windows at admission timestamps. "
                "S1/S3 can overlap. S2 counts waits per miss and per queued miss."
    }, indent=2) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
