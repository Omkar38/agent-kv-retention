# Learning-Augmented KV-Cache Retention for Tool-Using LLM Agents

Group 9 — CSE 542 / AMS 560, Stony Brook University, Fall 2026.
David Mei · Omkar Lashkare · Brian Park · Zijie Shen · Hangting Lu.

## Repository & frozen version

- Public repository: https://github.com/Omkar38/agent-kv-retention
- Submission branch: `main`.
- Documentation review date: December 10, 2026 (US Eastern).
- Frozen experimental integration snapshot: [66f16da4d19a2ada4f4a2e1892be77b9c1e6a8c2](https://github.com/Omkar38/agent-kv-retention/tree/66f16da4d19a2ada4f4a2e1892be77b9c1e6a8c2).
- Frozen implementation and original verification-documentation snapshot: [852df111fe24766a9cbe1fc84dd593094f271217](https://github.com/Omkar38/agent-kv-retention/tree/852df111fe24766a9cbe1fc84dd593094f271217), December 10, 2026. This contains the integrated implementation, report-support scripts and the original S3 diagnostic. Subsequent documentation changes and removal of a tracked Python bytecode cache do not modify its source code or numerical outputs.

- Frozen reviewed source snapshot: [1f07d30ed4164e49536a9431d445da7a47607fac](https://github.com/Omkar38/agent-kv-retention/tree/1f07d30ed4164e49536a9431d445da7a47607fac), December 10, 2026 (US Eastern), incorporating the final repository cleanup.

The final report is supplied separately. The latest review copy, `AgentKV_Group9_Final_Report_with_Contributions.pdf`, consists of 15 research-report pages plus one member-contributions page. Its numerical experiments refer to snapshot `66f16da` and earlier provenance recorded in the result manifests (for example, [final validation manifest](results/final_validation/manifest.json)). The frozen reviewed implementation snapshot above can be checked out by its full SHA rather than relying on a moving branch.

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
- [Historical simulator results](results/policy/REPORT.md) are **provisional**, not evidence of deployed performance. The final report describes S1 resident-cache admission double counting, S2 premature residency mutation during queued re-prefill, and S3 active decoding eviction without re-prefill accounting. The older Continuum-style implementation also overweights the tail. The final single-pause validation uses the corrected empirical TTL objectives; the historical simulator uses earlier q50/q90 predictors. See [audit status](docs/final_report/README.md) and the original S3 diagnostic in [`analysis/simulator_audit/`](analysis/simulator_audit/README.md), which measures that approximately 50–58% of evictions at 600K/8× hit a session that was not paused and that all seven policies land within roughly 0.2% of each other in the diagnostic after previously uncharged re-prefill is charged. Modern prefix-caching engines already retain reusable blocks until pressure causes eviction; immediate eviction is an artificial comparison baseline, not a claim about all current engines.
- [Independent Week 6 FIFO replay](week6/WEEK6_REPORT.md) is separate from the main simulator.
- No engine-integrated prototype, offload tier, fully calibrated c, corrected coupled simulator or nonlinear-cost policy reruns are claimed.

## Architecture & execution path

The implementation is a trace-driven offline evaluation, not a deployed inference engine. The primary experiment is orchestrated by `experiments/run_final_validation.py`; the historical simulator and hardware measurement are separate execution paths.

```text
TraceLab v0.0.1 (raw DuckDB; not bundled)
  -> week3/build_pause_table.py
  -> analysis/validation/build_pause_handoff.py
  -> analysis/dataset/pause_handoff.parquet (bundled)
       |
       +-> experiments/run_classifier.py: feature_frame()
       |     -> src/costs.py: B, c, b, OPT
       |     -> src/features.py: current-call and history features
       |     -> experiments/run_features.py: build_model(), fit_calibrated()
       |          (histogram gradient boosting + isotonic calibration)
       |     -> src/final_validation.py: choose_policy(), lambda_ttl(),
       |          EmpiricalTTL (fit on training sessions)
       |     -> experiments/run_final_validation.py: cost scoring,
       |          grouped outer folds and paired session bootstrap
       |     -> results/final_validation/
       |
       +-> week4_handoff.py -> results/week4_handoff/ (predictions)
             -> src/data.py -> src/policies.py + src/sim.py
             -> experiments/run_sweeps.py / run_scarce.py
             -> results/policy/ (provisional system simulation)

Separate A100 benchmark:
  experiments/benchmark_prefill.py -> measured prefill CSV/JSON
  -> experiments/fit_prefill_scaling.py -> scaling fit and projections
  -> results/calibration/ (not fed back into the policy runs)
```

| Stage | Inputs and actual operation | Outputs |
| --- | --- | --- |
| Pause extraction and validation | [build_pause_table.py](week3/build_pause_table.py) extracts round-level timestamps, pause durations and context from TraceLab; [build_pause_handoff.py](analysis/validation/build_pause_handoff.py) categorizes rows, creates candidate features and assigns session splits. | Version-2 pause table and canonical 357,161-row, 33-column Parquet handoff. |
| Cohort and features | [feature_frame](experiments/run_classifier.py) reads the canonical handoff, selects finite positive tool pauses and attaches tool signatures; [features.py](src/features.py) sorts by session and round and constructs shifted history features. | 311,764 supervised observations across 3,666 sessions; call-only and call-plus-history feature sets. |
| Cost model | [costs.py](src/costs.py) maps context size to B=n/r+q, c and b=B/c. The default modeled settings are r=10,000 tokens/s, M=300,000 tokens, c0=0.4, q=0. | Break-even thresholds, long-pause training labels 1[T>=b], policy cost and per-pause OPT under fixed and proportional c. |
| Prediction and policy | [run_features.py](experiments/run_features.py) builds the final histogram gradient-boosting classifier and calibrates it on a 25% held-out subset of fit sessions (with an uncalibrated fallback if a split has no positive labels); [classifier.py](src/classifier.py) contains the earlier classifier and bit-level analysis; [final_validation.py](src/final_validation.py) selects lambda and threshold on separate tuning sessions, maps probabilities to retention times lambda*b or b/lambda, and fits both empirical TTL objectives on outer training sessions. | Held-out probabilities, retention times, tuned parameters and baseline decisions. |
| Final evaluation | [run_final_validation.py](experiments/run_final_validation.py) uses five session-grouped outer folds, 20% inner tuning sessions, seed 560 and vectorized CostModel scoring. It pools held-out costs and calls the paired session-bootstrap helper in [run_feature_cv.py](experiments/run_feature_cv.py). | [summary.csv](results/final_validation/summary.csv), [fold_selection.csv](results/final_validation/fold_selection.csv), [paired_bootstrap.csv](results/final_validation/paired_bootstrap.csv), manifest. |
| Historical evaluation | [week4_handoff.py](week4_handoff.py) generates held-out duration predictions; [data.py](src/data.py) rejoins them to canonical context sizes; [policies.py](src/policies.py), [evaluate.py](src/evaluate.py) and [sim.py](src/sim.py) implement scalar policy scoring and the separate event replay. | Historical ablations and provisional multi-request results in results/policy/. |
| Hardware measurement | [benchmark_prefill.py](experiments/benchmark_prefill.py) times synchronized CUDA forward passes; [fit_prefill_scaling.py](experiments/fit_prefill_scaling.py) fits the measured medians. | Raw measurements, fit coefficients and extrapolations under results/calibration/. |

The final grouped validation does not run the historical simulator or require a GPU. Its vectorized policy and empirical TTLs live in `src/final_validation.py`, while `src/policies.py` and `src/evaluate.py` are used by historical experiments. The classifier sees candidate decision-time metadata and earlier observed pauses, not the current outcome as a feature; the retrospective cohort and incomplete trace-timing certification remain limitations.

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

## Environment & dependencies

The root [requirements.txt](requirements.txt) includes [week4/requirements.txt](week4/requirements.txt) and DuckDB. The CPU pipeline uses NumPy, pandas, PyArrow, scikit-learn, matplotlib, joblib and DuckDB; GPU benchmarking additionally requires PyTorch, Transformers and Accelerate. The dependency files specify minimum versions, not an exact cross-platform lock.

| Run | Recorded environment |
| --- | --- |
| Historical CPU policy experiments | Python 3.13.7, macOS 26.5 ARM64 (see [policy manifest](results/policy/manifest.json) and [feature CV manifest](results/policy/feature_cv_manifest.json)). |
| December 9 CPU verification | Linux x86-64, Python 3.13, NumPy 2.5, pandas 3.0, scikit-learn 1.9.1, as reported in Section 7 of the final PDF. Exact patch versions and a complete CPU lockfile were not recorded in the available verification artifacts. |
| Week 9 GPU measurements | Stony Brook SeaWulf, NVIDIA A100 80GB PCIe, Intel Xeon Gold 6338, Python 3.12.0, PyTorch 2.4.1+cu121 (CUDA 12.1), Transformers 4.57.6, float16; Llama uses SDPA and final-position logits. |
| GPU environment package inventory | NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, PyArrow 26.0.1, matplotlib 3.11.2, joblib 1.6.0, Accelerate 1.15.0, as recorded in the [GPU package inventory](results/calibration/week9_llama31_8b_2470268/python_packages.txt). These are GPU environment versions, not asserted to be the CPU verification versions. |

See the [Llama benchmark manifest](results/calibration/week9_llama31_8b_2470268/prefill_measurements.json), [Qwen benchmark manifest](results/calibration/week9_a100_2468998/prefill_measurements.json) and [SeaWulf setup](seawulf/README.md). The measured prefill jobs used two warmups and five measured repeats per context length. No GPU or model weights are needed to reproduce the CPU policy evaluation or fit saved timings.

## Reproduction procedure (installation and execution)

From a fresh clone (CPU suffices for all policy evaluation, figures and fitting to saved measurements). Use a disposable checkout for any regeneration that writes to committed result paths, including final validation:

```bash
git clone https://github.com/Omkar38/agent-kv-retention.git
cd agent-kv-retention
# Frozen reviewed source after repository cleanup.
git checkout --detach 1f07d30ed4164e49536a9431d445da7a47607fac
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# Basic tests (no GPU)
python3 -m unittest discover -s tests -p 'test_*.py'
python3 -m unittest discover -s week4/tests -p 'test_*.py'

# Final cross-validation (Table 6 and Figure 2 data; report: about 7 min)
python3 -m experiments.run_final_validation
# Recreate report-style figures directly from committed CSV/JSON (seconds; no retraining)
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
python3 -m experiments.run_sweeps  # historical manifest: about 19 min
python3 -m experiments.run_scarce  # historical manifest: about 16 min
python3 -m experiments.audit_simulator  # reconstructed audit; runtime not verified
```

For the original S3 diagnostic, use the [documented commands](analysis/simulator_audit/README.md#reproduce) after generating Week 4 predictions. The independent FIFO replay expects a separate input directory:
```bash
mkdir -p results/week6_inputs
cp results/week4_handoff/{simulator_all_tool_pauses.csv.gz,predictions_test.csv} results/week6_inputs/
python3 week6_simulatory.py
```

The derived datasets are committed; raw TraceLab v0.0.1 is not. See [dataset guide](analysis/dataset/README.md) and [Week 3](week3/README.md) for raw trace reconstruction. Seed 560 is used in the final validation, with fold-specific classifier seeds; package builds can affect predictions. See the verification summary below and [reproduction notes](docs/final_report/README.md). Runtime estimates are from the report or historical experiment manifests and depend on the machine.

For new GPU measurements only, see [SeaWulf instructions](seawulf/README.md). Historical data are already available and no new GPU run is needed for CPU reproduction.

## Verification & ownership

| Check | Result |
| --- | --- |
| Unit tests (group verification reported in the final PDF) | 59 pass in `tests/` and 12 in `week4/tests/` |
| What the tests cover | break-even `B/c` in both cost modes; λ = 1 equals break-even; the worst case `1 + 1/λ` is reached and never exceeded; recomputation never falls as the budget shrinks; history features never cross sessions or use the current row; cost-derived threshold; final-validation objectives against brute force; prefill fit on synthetic data |
| Final grouped validation rerun | `summary.csv` total cost ratios match the committed file exactly in all 10 rows (2026-12-09); one average-precision value differs in the 6th decimal |
| Scarce simulation rerun | the 6 prediction-free policies match `scarce.csv` exactly; λ / q90 differs by 0.2% because predictions were regenerated on another platform |
| Simulator audit | multi-request rankings are not robust to the decode-eviction issue; see [`analysis/simulator_audit/`](analysis/simulator_audit/README.md) and its [committed diagnostic CSV](analysis/simulator_audit/decode_eviction_diagnostic.csv) |

The S3 diagnostic CSV is direct supporting evidence for that separate configuration; it is not a reproduction of every percentage in the final PDF.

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
| Integration of branches, submission README | `final-integration` merged into `main`; `Readme.md` | Hangting Lu, Zijie Shen |

### Member contributions (final report, page 16)

The commit-based ownership table above describes code provenance. The final report's contributions page additionally records shared research, writing and presentation responsibilities, summarized below. These are complementary rather than competing attribution schemes.

| Member | Literature review | Reported project contributions |
| --- | --- | --- |
| David Mei | InferCept | Week 3 trace processing and workload characterization; Week 6 retention policy and simulator; presentation editing, preparation and final-report review. |
| Brian Park | Continuum | Extended Week 3 with David and Hangting; drafted the final report; reviewed presentations and weekly deliverables. |
| Hangting Lu | TraceLab | Collaborative Week 3 workload characterization; Week 4 prediction and error analysis; final integration and validation; presentation review. |
| Omkar Lashkare | SAGA | Week 7 baselines, offline optimum and sweeps; Week 9 experiments and hardware calibration; initial, progress and final presentations. |
| Zijie Shen | Purohit et al. | Consolidated the repository into main and updated the README. The commit-based table also records his simulator diagnostic. |

## References

[TraceLab](https://arxiv.org/abs/2606.30560), [Continuum](https://arxiv.org/abs/2511.02230), [InferCept](https://arxiv.org/abs/2402.01869), [CacheWise](https://arxiv.org/abs/2606.16824), [ConServe](https://arxiv.org/abs/2606.01839), [Choi and Joshi](https://arxiv.org/abs/2608.30830), Purohit, Svitkina and Kumar (NeurIPS 2018), Wei and Zhang (NeurIPS 2020). Full bibliography in the separately submitted PDF.
