"""Diagnostic for src/sim.py (agent-kv-retention, main a448bb7).
Usage, from the repo root:  python analysis/simulator_audit/diag_decode_evict.py <repo_dir> {orig|charge|fix} <policy>
orig   = unchanged simulator, only counts LRU victims that are not paused (mid-decode or queued for re-prefill)
charge = same victims, but such a session pays a serialised re-prefill before its next tool call
fix    = such sessions are never victims (budget may then be exceeded; peak reported)
Config matches run_scarce.py at 600K tokens, 8 replicas, arrival_scale 2000, c_mode fixed."""

import sys, os, json, time
repo, fix, policy_name = sys.argv[1], sys.argv[2] == "fix", sys.argv[3]
charge = sys.argv[2] == "charge"
sys.path.insert(0, repo); os.chdir(repo)
import numpy as np
from src.costs import CostModel
from src.data import load_evaluation_frame, training_durations
from src.policies import (always_retain, immediate_evict, make_break_even_ttl, make_clairvoyant,
                          make_fixed_ttl, make_lambda_policy, ContinuumStyle)
from src.sim import Simulator, replicate_sessions

class Instr(Simulator):
    """Same simulator; counts LRU victims that are mid-decode. fix=True skips them as victims."""
    def __init__(self, *a, fix=False, **k):
        self.fix = fix; self.paused = set(); self.evicted_decoding = set()
        self.n_victim_decoding = 0; self.n_victim_paused = 0
        self.n_free_readmit = 0; self.free_readmit_tokens = 0.0
        self.n_no_paused_victim = 0; self.peak_over = 0.0
        super().__init__(*a, **k)
    def _lru_victim(self, exclude):
        best, bt, others = None, float("inf"), 0
        for sid, s in self.resident.items():
            if sid == exclude: continue
            others += 1
            if self.fix and sid not in self.paused: continue
            if s.last_used < bt: best, bt = s, s.last_used
        if best is None:
            if others: self.n_no_paused_victim += 1
        elif best.session_id in self.paused: self.n_victim_paused += 1
        else:
            self.n_victim_decoding += 1; self.evicted_decoding.add(best.session_id)
        return best
    def _admit(self, s, tokens, now):
        super()._admit(s, tokens, now)
        self.peak_over = max(self.peak_over, self.used_tokens / self.budget)
    def _begin_pause(self, s, now):
        if s.cursor < len(s.pauses):
            if s.session_id in self.evicted_decoding and not s.resident:
                self.n_free_readmit += 1
                ctx = float(s.pauses.iloc[s.cursor]["context_tokens"])
                self.free_readmit_tokens += ctx
                if charge:
                    s.recomputed_tokens += ctx
                    prefill_s = ctx / self.cost.prefill_tokens_per_s
                    begin = max(now, self.gpu_free_at)
                    s.queue_delay_s += (begin - now) + prefill_s
                    self.gpu_free_at = begin + prefill_s
                    now = begin + prefill_s
                    self._advance_clock(now)
            self.evicted_decoding.discard(s.session_id)
            self.paused.add(s.session_id)
        super()._begin_pause(s, now)
    def _resume(self, s, now):
        self.paused.discard(s.session_id)
        super()._resume(s, now)

signal = "hgb_q90" if policy_name.endswith("q90") else "hgb_q50"
base = load_evaluation_frame(model=signal)
cost = CostModel(c_mode="fixed")
if policy_name == "always_retain_lru": pol = always_retain
elif policy_name == "immediate_evict": pol = immediate_evict
elif policy_name == "break_even_ttl": pol = make_break_even_ttl(cost)
elif policy_name == "clairvoyant_per_pause": pol = make_clairvoyant(cost)
elif policy_name == "fixed_ttl": pol = make_fixed_ttl(float(np.median(cost.break_even(base["context_tokens"].to_numpy()))))
elif policy_name == "continuum_style":
    tr = training_durations(); pol = ContinuumStyle(cost).fit(tr["tool_key"], tr["pause_s"])
elif policy_name == "lambda_0.5_q90": pol = make_lambda_policy(cost, 0.5)
else: raise SystemExit("unknown policy " + policy_name)
frame = replicate_sessions(base, 8)
t = time.time()
sim = Instr(frame, pol, cost, kv_budget_tokens=600_000, arrival_scale=2000.0, fix=fix)
rep = sim.run()
rep.update(policy=policy_name, mode=sys.argv[2], n_sessions=int(frame.session_id.nunique()),
           n_victim_decoding=sim.n_victim_decoding, n_victim_paused=sim.n_victim_paused,
           n_free_readmit=sim.n_free_readmit, free_readmit_tokens=sim.free_readmit_tokens,
           n_no_paused_victim=sim.n_no_paused_victim, peak_used_over_budget=sim.peak_over,
           runtime_s=time.time() - t)
print(json.dumps(rep))
