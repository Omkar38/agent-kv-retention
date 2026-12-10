# Learning-Augmented KV-Cache Retention for Tool-Using LLM Agents

Group 9 — CSE 542 / AMS 560, Stony Brook University, Fall 2026.
David Mei · Omkar Lashkare · Brian Park · Zijie Shen · Hangting Lu.

**Submission candidate:** `final-integration`. The December 9, 2026 15-page final PDF is submitted separately. Its numerical experiments refer to snapshot `66f16da` and earlier provenance recorded in the result manifests. This update aligns documentation with that report; it does not change the historical policy or simulator results.

## Completed contributions and final findings

1. TraceLab pause extraction and decision-oriented prediction: 357,161 categorized records; 311,764 positive supervised tool pauses from 3,666 sessions. The canonical dataset is [analysis/dataset/pause_handoff.parquet](analysis/dataset/pause_handoff.parquet). Current-call metadata are decision-time candidates, not fully certified online observations; the history features use earlier rows and include leakage checks.
2. Adaptation of the deterministic learning-augmented ski-rental policy (Purohit et al., NeurIPS 2018). For fixed positive costs per pause, C(τ,T)=c min(T,τ)+B 1[T>τ], b=B/c, OPT=min(cT,B). Retain for λb on a predicted long pause and b/λ otherwise. Consistency 1+λ for a correct bit; robustness 1+1/λ for an arbitrary bit. These are per-pause guarantees, not system-level guarantees.
3. Final grouped 5-fold validation with inner-session parameter tuning: history-based retention improves normalized modeled cost over break-even by **3.47% (fixed c)** and **4.91% (proportional c)**. See [summary](results/final_validation/summary.csv), [paired bootstrap](results/final_validation/paired_bootstrap.csv), [fold selection](results/final_validation/fold_selection.csv), and [proof](docs/FINAL_PRESENTATION_VALIDATION.md).

| Policy | Fixed c | Proportional c |
| --- | ---: | ---: |
| Break-even | 1.481 | 1.419 |
| Week-4 features | 1.483 | 1.405 |
| Session history | 1.430 | 1.349 |
| Full-timeout empirical TTL | 1.869 | 2.220 |
| Actual-hold empirical TTL | 1.368 | 1.355 |

Lower is better (total modeled cost / total per-pause OPT). The actual-hold TTL beats our policy under fixed c and the difference is not statistically significant under proportional c. Bootstrap intervals condition on the fitted models. Both empirical TTLs are objective-level reconstructions, not full Continuum implementations.

## Hardware and simulator status

- [Week 9 calibration](docs/WEEK9_CALIBRATION.md): real A100 80GB PCIe prefill measurements for Qwen2.5-7B and Llama-3.1-8B. Llama throughput decreases from 11,270 tokens/s at 4K to 5,507 at 64K. At the trace median (122,065 tokens), the fitted nonlinear prefill estimate is 33.09 s versus 12.77 s using the measured median flat rate (2.59×) or 12.21 s using the original 10,000 tokens/s assumption (2.71×). Estimates beyond 64K are extrapolated; 237K exceeds the model's configured 131,072 context limit. Occupancy cost c remains uncalibrated, and the nonlinear fit was not integrated into the policy runs.
- [Historical simulator results](results/policy/REPORT.md) are **provisional**, not evidence of deployed performance. The final report describes S1 resident-cache admission double counting, S2 premature residency mutation during queued re-prefill, and S3 active decoding eviction without re-prefill accounting. The older Continuum-style implementation also overweights the tail. The final single-pause validation uses the corrected empirical TTL objectives; the historical simulator uses earlier q50/q90 predictors. See [audit status](docs/final_report/README.md) and the original S3 diagnostic in [`analysis/simulator_audit/`](analysis/simulator_audit/README.md), which measures that 50–57% of evictions at 600K/8× hit a session that was not paused and that all seven policies land within 0.2% of each other once the uncharged re-prefill is charged. Modern prefix-caching engines already retain reusable blocks until pressure causes eviction; immediate eviction is an artificial comparison baseline, not a claim about all current engines.
- [Independent Week 6 FIFO replay](week6/WEEK6_REPORT.md) is separate from the main simulator.
- No engine-integrated prototype, offload tier, fully calibrated c, corrected coupled simulator or nonlinear-cost policy reruns are claimed.

## Repository map

| Path | Purpose |
| --- | --- |
| week3/ and analysis/ | Pause extraction, canonical dataset, workload characterization |
| week4_handoff.py, week4/ | Historical duration prediction, validation and handoff |
| src/costs.py, src/policies.py, src/evaluate.py | Cost model, retention policies, scoring |
| src/features.py, src/classifier.py | Session-history classifier |
| src/final_validation.py, experiments/run_final_validation.py | Final grouped validation and empirical TTL objectives |
| src/sim.py, experiments/run_sweeps.py, experiments/run_scarce.py | Historical provisional simulator |
| analysis/simulator_audit/ | Original S3 decode-eviction diagnostic for src/sim.py |
| experiments/audit_simulator.py | Independently reconstructed audit instrumentation |
| experiments/benchmark_prefill.py, experiments/fit_prefill_scaling.py, seawulf/ | GPU benchmark and scaling analysis |
| results/ | Committed historical and final numerical artifacts |
| docs/final_report/ | Report reproduction notes and reconstructed figure script |
| tests/, week4/tests/ | Unit test suites |

The older [October project report](docs/PROJECT_REPORT.md) and [policy report](results/policy/REPORT.md) are historical; the final grouped validation supersedes exploratory parameter-selected CV claims.

## Installation and execution

From a fresh clone (CPU suffices for all policy evaluation, figures and fitting to saved measurements). Use a disposable checkout for any regeneration that writes to committed result paths, including final validation:

```bash
git clone --branch final-integration https://github.com/Omkar38/agent-kv-retention.git
cd agent-kv-retention
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# Basic tests (no GPU)
python3 -m unittest discover -s tests -p 'test_*.py'
python3 -m unittest discover -s week4/tests -p 'test_*.py'

# Final cross-validation (Table 6)
python3 -m experiments.run_final_validation
# Recreate report-style figures directly from committed CSV/JSON (no retraining)
python3 docs/final_report/make_figures.py . docs/final_report/figures
# Fit from already collected GPU timings (CPU)
python3 -m experiments.fit_prefill_scaling \
  --measurements results/calibration/week9_llama31_8b_2470268/prefill_measurements.csv \
  --out-dir results/calibration/reproduced_llama_fit
```

Run the following only if reproducing historical ablations or provisional simulator outputs; these commands can overwrite historical result paths, so use a separate checkout if preserving them.

```bash
bash week4/run_week4.sh
bash week4/run_remaining.sh
python3 -m experiments.run_single_pause
python3 -m experiments.run_classifier
python3 -m experiments.run_features
python3 -m experiments.run_feature_cv
python3 -m experiments.run_sweeps
python3 -m experiments.run_scarce
python3 -m experiments.audit_simulator
```

The independent FIFO replay expects a separate input directory:
```bash
mkdir -p results/week6_inputs
cp results/week4_handoff/{simulator_all_tool_pauses.csv.gz,predictions_test.csv} results/week6_inputs/
python3 week6_simulatory.py
```

The derived datasets are committed; raw TraceLab v0.0.1 is not. See [dataset guide](analysis/dataset/README.md) and [Week 3](week3/README.md) for raw trace reconstruction. Seed 560 is used in the final validation, with fold-specific classifier seeds; package builds can affect predictions. The final report's claimed exact reproduction and test counts need the original verification records to independently confirm them. The dependency list specifies minimum versions rather than a frozen verification environment. See [reproduction notes](docs/final_report/README.md).

For new GPU measurements only, see [SeaWulf instructions](seawulf/README.md). Historical data are already available and no new GPU run is needed for CPU reproduction.

## Verification and ownership

| Check | Result |
| --- | --- |
| Unit tests | 59 pass in `tests/` and 12 in `week4/tests/` |
| What the tests cover | break-even `B/c` in both cost modes; λ = 1 equals break-even; the worst case `1 + 1/λ` is reached and never exceeded; recomputation never falls as the budget shrinks; history features never cross sessions or use the current row; cost-derived threshold; final-validation objectives against brute force; prefill fit on synthetic data |
| Final grouped validation rerun | `summary.csv` total cost ratios match the committed file exactly in all 10 rows (2026-12-09); one average-precision value differs in the 6th decimal |
| Scarce simulation rerun | the 6 prediction-free policies match `scarce.csv` exactly; λ / q90 differs by 0.2% because predictions were regenerated on another platform |
| Simulator audit | multi-request rankings are not robust to the decode-eviction issue; see [`analysis/simulator_audit/`](analysis/simulator_audit/README.md) |

Ownership below is derived from `git log` over the listed paths, so it reflects
who committed each component rather than the roles planned at the start.

| Component | Paths | Commits by |
| --- | --- | --- |
| Pause table and workload characterization | `week3/` | Brian Park |
| TraceLab statistics | `analysis/trace_facts/` | mainly Hangting Lu, David Mei |
| Trace validation and canonical dataset | `analysis/validation/`, `analysis/dataset/` | Hangting Lu |
| Week 4 duration predictor | `week4_handoff.py`, `week4/` | Hangting Lu, David Mei |
| Cost model, policies, simulator, evaluation, classifier, history features | `src/` (except `final_validation.py`), `experiments/run_*` (except final validation), `make_figures.py` | Omkar Lashkare |
| Final grouped validation | `src/final_validation.py`, `experiments/run_final_validation.py` | Hangting Lu |
| Week 9 prefill calibration | `experiments/benchmark_prefill.py`, `calibrate_costs.py`, `fit_prefill_scaling.py`, `seawulf/` | Omkar Lashkare, Hangting Lu |
| Independent Week 6 simulator | `week6_simulatory.py`, `week6/` | David Mei |
| Simulator audit | `analysis/simulator_audit/` | Zijie Shen |
| Integration of branches, submission README | `final-integration`, `Readme.md` | Hangting Lu, Zijie Shen |

## References

[TraceLab](https://arxiv.org/abs/2606.30560), [Continuum](https://arxiv.org/abs/2511.02230), [InferCept](https://arxiv.org/abs/2402.01869), [CacheWise](https://arxiv.org/abs/2606.16824), [ConServe](https://arxiv.org/abs/2606.01839), [Choi and Joshi](https://arxiv.org/abs/2608.30830), Purohit, Svitkina and Kumar (NeurIPS 2018), Wei and Zhang (NeurIPS 2020). Full bibliography in the separately submitted PDF.
