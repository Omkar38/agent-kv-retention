# agent-kv-retention

**Learning-Augmented KV-Cache Retention for Tool-Using LLM Agents**

How should an LLM serving system spend its GPU memory across many concurrent agent sessions that keep pausing for tool calls?

> **Status (December 8, 2026 — integration candidate for team review):** Weeks 3–9 complete. Week 9 adds the first hardware measurement: A100 prefill throughput to 64K context, which shows prefill is quadratic in context and that a flat rate understates `B` at trace scale by ~2.6x. Earlier weeks: Pause table, validated handoff dataset, duration prediction, retention policies, discrete-event simulator, offline optimum, the full prediction-quality sweep, a predictor retrained on the decision itself, and the session-history features that make prediction-aware retention beat the prediction-free rule.
>
> 📄 **Full narrative report: [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md)** ([PDF](docs/PROJECT_REPORT.pdf)) · technical results: [`results/policy/REPORT.md`](results/policy/REPORT.md)
>
> Prefill measurements inform `B`, but the historical policy and simulator results retain their original uncalibrated parameters. `B` is **partly hardware-calibrated** (A100 80GB, Llama-3.1-8B, contexts to 64K — Week 9); `c` is **not**. Absolute GPU-seconds therefore remain non-comparable and every claim is still a comparison between policies under one shared model. Nothing here measures GPU KV-cache residency: pauses remain trace-derived proxies.

> **Canonical dataset:** `analysis/dataset/pause_handoff.parquet` — the Version 2 all-row categorized handoff (357,161 rows, 33 columns). Regenerate with `analysis/validation/build_pause_handoff.py`. See the [dataset guide](analysis/dataset/README.md). Do not use older filtered Parquet files.

---


## Final integration — read first

This branch consolidates existing work for group review. No new experimental runs or hardware measurements are claimed. The October report and older policy CSVs are historical, not the final statistical conclusions.

- [Final grouped validation and proof](docs/FINAL_PRESENTATION_VALIDATION.md), [summary](results/final_validation/summary.csv), [bootstrap intervals](results/final_validation/paired_bootstrap.csv): history-based policy improves modeled cost over break-even by 3.47% (fixed c) and 4.91% (proportional c). It loses to actual-hold empirical TTL under fixed c and is not significantly different under proportional c. Full-timeout and actual-hold baselines are objective-level reconstructions, not a full Continuum reproduction.
- [Week 9 hardware measurements](docs/WEEK9_CALIBRATION.md): A100 prefill timings up to 64K; extrapolation beyond the measurement range is not direct measurement. The nonlinear fit has not been integrated into the historical policy runs; c remains uncalibrated.
- [Independent Week 6 simulator](week6/WEEK6_REPORT.md) and [code](week6_simulatory.py): separate FIFO replay, not a replacement for src/sim.py. The historical multi-request results use earlier predictors, not the final history classifier.
- [Simulator audit](analysis/simulator_audit/README.md): in `src/sim.py`, a session evicted while decoding or waiting for re-prefill is re-admitted without re-prefill. The presented multi-request numbers are unchanged; with that recompute charged, all seven policies converge (600K, 8×), so the multi-request ranking is not robust.
- Updated Week 4 artifacts and code from the later Week 4 correction commits are included; older committed downstream outputs are preserved with their original provenance. See [integration notes](docs/INTEGRATION_REVIEW.md).

## Implementation and reproduction

This section explains what the code does and how to rerun it. Commit hashes come from the
manifests (or `git_commit.txt`) each experiment writes into `results/`. Authorship comes from `git log`.

### 1. Repository and frozen version

- **Repository:** https://github.com/Omkar38/agent-kv-retention
- **Frozen version for the final report:** branch `final-integration`, commit
  `66f16da4d19a2ada4f4a2e1892be77b9c1e6a8c2` (2026-12-08), plus `analysis/simulator_audit/`
  (PR #4: documentation and a diagnostic only, no change to code or results).
- **Canonical input:** `analysis/dataset/pause_handoff.parquet`, 357,161 rows × 33 columns,
  derived from the public [TraceLab v0.0.1](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.1)
  coding-agent trace. The raw trace is not in the repository.
- **Commit that produced each committed result:**

| Result | Script | Commit in its manifest |
|---|---|---|
| Single-pause policy scores, error sweep (`results/policy/`) | `experiments/run_single_pause.py` | `c6562e6` |
| Budget × load simulation (`results/policy/sweeps.csv`) | `experiments/run_sweeps.py` | `c6562e6` |
| Scarce-memory simulation (`results/policy/scarce.csv`) | `experiments/run_scarce.py` | `0f1a1f1` |
| Decision classifier (`results/policy/classifier_*`) | `experiments/run_classifier.py` | `3beb719` |
| Session-history features and 5-fold CV (`results/policy/feature_*`) | `experiments/run_features.py`, `run_feature_cv.py` | `f39d575` |
| Final grouped validation (`results/final_validation/`) | `experiments/run_final_validation.py` | `1fd5d98` |
| Week 4 extended analysis (`results/week4_extended/`) | `week4/run_remaining.sh` | `91fe930` |
| A100 prefill, Qwen2.5-7B, 1K–8K (`results/calibration/week9_a100_2468998/`) | `seawulf/week9_a100.slurm` | `b1e5a58` |
| A100 prefill, Llama-3.1-8B, 1K–64K (`results/calibration/week9_llama31_8b_2470268/`) | `seawulf/week9_a100.slurm` | `b073ede` |

### 2. Architecture and execution path

```
TraceLab v0.0.1 trace (syfi_coding_trace.duckdb, external)
 └─ week3/build_pause_table.py ............ one row per agent pause (Version 2)
     └─ analysis/validation/build_pause_handoff.py
         └─ analysis/dataset/pause_handoff.parquet   ← every experiment starts here
             ├─ week4_handoff.py ........... HGB duration predictor → results/week4_handoff/predictions_*.csv
             │   └─ src/data.py ............ joins predictions to pauses (held-out sessions)
             │       ├─ experiments/run_single_pause.py   per-pause cost: src/costs.py, src/policies.py, src/evaluate.py
             │       └─ experiments/run_sweeps.py, run_scarce.py   multi-request: src/sim.py
             ├─ experiments/run_classifier.py, run_features.py, run_feature_cv.py
             │       P(T ≥ b) classifier with session history: src/classifier.py, src/features.py
             └─ experiments/run_final_validation.py   grouped CV behind the final slide: src/final_validation.py
experiments/benchmark_prefill.py (A100) → calibrate_costs.py → fit_prefill_scaling.py   Week 9 prefill measurements
experiments/make_figures.py → results/figures/
```

What each part computes:

- **Cost model (`src/costs.py`).** A pause of unknown length `T` kept for at most `τ` costs
  `c·min(T, τ) + B·1[T > τ]`. `B = context_tokens / prefill_tokens_per_s`. `c` is either fixed
  per session (`c_mode="fixed"`) or proportional to the cache's share of the KV budget
  (`"proportional"`). Break-even is `b = B/c`.
- **Policies (`src/policies.py`).** Each policy is a function from a `Decision` (predicted duration,
  context length, tool) to a retention time `τ`: immediate eviction, always-retain, fixed TTL,
  break-even TTL, Continuum-style TTL fitted on training sessions, the λ-policy, and a per-pause
  clairvoyant that alone sees the true duration. The λ-policy reads one bit, whether the prediction
  says `T ≥ b`. It then keeps the cache for `λ·b` if the bit says long and `b/λ` if it says short.
  `λ = 1` is the break-even rule.
- **Single-pause evaluation (`src/evaluate.py`).** Scores every held-out pause independently and
  reports total cost relative to the clairvoyant, the cost decomposition, and a worst-case probe.
- **Predictors.** `week4_handoff.py` trains histogram gradient boosting on pre-decision features
  (tool, input size, context, turn), with train/validation/test split by session.
  `src/classifier.py` predicts `P(T ≥ b)` directly and derives its acting threshold from the cost model.
  `src/features.py` adds session-history features and asserts that no row sees its own or a later outcome.
- **Final validation (`src/final_validation.py`).** Grouped 5-fold CV by session. λ and the threshold
  are tuned only on inner sessions, scored on disjoint outer sessions, with a 2,000-resample paired
  session bootstrap.
- **Simulator (`src/sim.py`).** Discrete-event replay of sessions against a fixed KV-token pool. Events
  are decode end, tool return and TTL expiry. When the pool is full an LRU victim is evicted. A
  returning session whose cache is gone waits for a serialized re-prefill of its whole context.
  Known issue: a session evicted while decoding or waiting for re-prefill is re-admitted without
  re-prefill. See [`analysis/simulator_audit/`](analysis/simulator_audit/README.md).
- **Hardware (`experiments/benchmark_prefill.py`).** Times one synchronized forward pass per context
  length on a CUDA GPU (warmups discarded). `fit_prefill_scaling.py` fits `t(n) = c + a·n + b·n²`.

### 3. Environment and dependencies

- **Python and packages for all CPU experiments:** `week4/requirements.txt` (numpy, pandas, pyarrow,
  scikit-learn, matplotlib, joblib). It gives minimum versions only.
  - Committed results were produced with Python 3.13.7 on macOS arm64 (Week 4 extended analysis: 3.11.17).
  - Last checked on 2026-12-09 on Linux with Python 3.13.18, numpy 2.5.3, pandas 3.0.5,
    scikit-learn 1.9.1, pyarrow 26.0.1 and matplotlib 3.11.2.
- **Hardware:** everything except Week 9 runs on CPU. The reruns listed under Verification ran on a
  2-core, 7 GB Linux machine.
- **Rebuilding the dataset (optional):** `duckdb` and the ~100 MB TraceLab trace; steps in
  [`analysis/validation/README.md`](analysis/validation/README.md).
- **Week 9 only:**
  - NVIDIA A100 80GB PCIe on Stony Brook SeaWulf, Python 3.12.0, torch 2.4.1+cu121,
    transformers 4.57.6, accelerate 1.15.0.
  - `meta-llama/Llama-3.1-8B` is a gated Hugging Face model and needs an access token.
  - Full package lists are in `results/calibration/*/python_packages.txt`; setup is in
    [`seawulf/README.md`](seawulf/README.md).
- **Report PDF:** pandoc and tectonic.
- **Known non-determinism:** `HistGradientBoostingRegressor` results differ slightly across
  platforms (see the reproducibility caveat below).

### 4. Reproduction procedure

Run from the repository root. Each step overwrites the committed CSVs in its `results/` folder, so
`git diff results/` after a step shows whether it reproduced.

```bash
git clone https://github.com/Omkar38/agent-kv-retention && cd agent-kv-retention
git checkout 66f16da4d19a2ada4f4a2e1892be77b9c1e6a8c2
python3 -m pip install -r week4/requirements.txt

# 1. Duration predictor (writes results/week4_handoff/predictions_*.csv, needed by steps 2-3)
bash week4/run_week4.sh
bash week4/run_remaining.sh                 # Week 4 extended analysis

# 2. Single-pause policy evaluation
python3 -m experiments.run_single_pause

# 3. Multi-request simulation
python3 -m experiments.run_sweeps           # ~19 min recorded
python3 -m experiments.run_scarce           # ~16 min recorded

# 4. Decision classifier and session-history features
python3 -m experiments.run_classifier
python3 -m experiments.run_features
python3 -m experiments.run_feature_cv

# 5. Final grouped validation (numbers on the final slide)
python3 -m experiments.run_final_validation

# 6. Figures and tests
python3 -m experiments.make_figures
python3 -m unittest discover -s tests -p 'test_*.py'
python3 -m unittest discover -s week4/tests -p 'test_*.py'
```

- **Week 9 (needs SeaWulf):** `sbatch seawulf/week9_a100.slurm`. Then run
  `python3 -m experiments.fit_prefill_scaling --measurements results/calibration/<run>/prefill_measurements.csv --out-dir results/calibration/<run>`.
- **Simulator audit:** commands in [`analysis/simulator_audit/README.md`](analysis/simulator_audit/README.md).
- **Run times:** the recorded times come from the manifests, measured on the authors' Mac. A run that
  rebuilds the pause table from TraceLab follows [`week3/README.md`](week3/README.md) first.

### 5. Verification and ownership

**Verification**

| Check | Result |
|---|---|
| Unit tests on the frozen commit | 59 pass in `tests/` and 12 in `week4/tests/` (2026-12-09) |
| What the tests cover | break-even `B/c` in both cost modes; λ = 1 equals break-even; the worst case `1 + 1/λ` is reached and never exceeded; recomputation never falls as the budget shrinks; history features never cross sessions or use the current row; cost-derived threshold; final-validation objectives against brute force; prefill fit on synthetic data |
| Final grouped validation rerun on the frozen commit | `summary.csv` total cost ratios match the committed file exactly in all 10 rows (2026-12-09); one average-precision value differs in the 6th decimal |
| Scarce simulation rerun (`main` @ `a448bb7`) | the 6 prediction-free policies match `scarce.csv` exactly; λ / q90 differs by 0.2% because predictions were regenerated on another platform |
| Simulator audit | multi-request rankings are not robust to the issue in §2; see `analysis/simulator_audit/` |

**Ownership (from `git log` on the frozen commit)**

| Component | Paths | Commits by |
|---|---|---|
| Pause table and workload characterization | `week3/` | Brian Park |
| TraceLab statistics | `analysis/trace_facts/` | mainly hangting, David Mei |
| Trace validation and canonical dataset | `analysis/validation/`, `analysis/dataset/` | hangting (dataset uploads also by 汤圆吸水不膨胀) |
| Week 4 duration predictor | `week4_handoff.py`, `week4/` | hangting, David Mei |
| Cost model, policies, simulator, evaluation, classifier, history features | `src/` (except `final_validation.py`), `experiments/run_*` (except final validation), `make_figures.py` | Omkar Lashkare |
| Final grouped validation | `src/final_validation.py`, `experiments/run_final_validation.py` | hangting |
| Week 9 prefill calibration | `experiments/benchmark_prefill.py`, `calibrate_costs.py`, `fit_prefill_scaling.py`, `seawulf/` | Omkar Lashkare, hangting |
| Independent Week 6 simulator | `week6_simulatory.py`, `week6/` | David Mei |
| Simulator audit | `analysis/simulator_audit/` | Zijie Shen |
| Integration of branches | `final-integration` | hangting |

The [Team](#team) table lists the roles planned at the start of the project.

## The problem

LLM inference servers hold the key-value (KV) caches of many concurrent sessions in one fixed GPU memory pool. When the pool fills, arriving requests queue.

Tool-using agents break this. An agent generates a step, pauses to run tests or search a repository, then resumes with the tool output appended to a context that may span tens of thousands of tokens. During the pause the session generates nothing, but its KV cache still occupies GPU memory.

Current engines evict a cache as soon as decoding finishes, assuming a request that stops generating is complete. For an agent that assumption is wrong on every turn, and the returning request pays a full prefill recomputation plus the queueing delay incurred behind whatever was admitted in its place.

So at each pause the system must choose how long to retain the cache, without knowing how long the pause will last:

| Choice | Benefit | Cost |
|---|---|---|
| **Retain** in GPU memory | Instant resume | Holds memory others need, for unknown duration |
| **Offload** to host memory | Frees GPU memory | PCIe transfer both ways |
| **Drop** and recompute | Frees memory immediately | Full prefill on resume, plus re-queueing |

Tool-call durations make this hard. On SWE-Bench they average 925 ms with a standard deviation of 3,550 ms; the slowest 10% of `cd` calls account for 94.1% of that tool's total delay ([Continuum, arXiv:2511.02230](https://arxiv.org/abs/2511.02230)). A few very slow calls cause almost all the waiting, so predicting the average is not good enough.

## Cost model

For a paused request retained for time `τ`, with unobserved pause duration `T`:

```
C(τ, T) = c · min(T, τ) + B · 1[T > τ]
```

- `c` — per-second opportunity cost of occupying GPU memory
- `B` — eviction penalty: recompute or reload, plus queueing on return

The prediction-free break-even retention time is `B/c`, making this structurally a ski-rental decision. Two caveats we carry: `B` scales with context length so it varies per request, and `c` depends on load. We fix `c` in the core model and study the load-dependent case in simulation.

## Research question

> How should a serving system use imperfect predictions of tool-call duration to set KV-cache retention times, so as to approach the clairvoyant optimum when predictions are accurate without falling behind prediction-free policies when they are not?

## Gap

Continuum derives its TTL properly, selecting the retention time that maximizes expected net benefit against memory-occupancy cost. But its distribution is per-tool — conditioned on nothing about the specific call — and it is always fit to the same workload it is evaluated on. No published result says what happens when the recorded distribution and the live one diverge.

Meanwhile [Choi & Joshi](https://arxiv.org/abs/2608.30830) and [ConServe](https://arxiv.org/abs/2606.01839) argue per-request prediction may be unnecessary at all. The literature disagrees and nobody has tested the disagreement directly.

**We treat prediction quality as an independent variable** and characterize the regimes where prediction-aware retention beats prediction-free retention. The single-pause policy has a formal consistency and robustness guarantee; multi-request behavior is evaluated empirically.

## What we build

- **Discrete-event simulator** — trace-driven, fixed KV budget, LRU eviction, serialised re-prefill *(done — `src/sim.py`; hardware calibration still outstanding)*
- **Duration predictor** — GBM on tool identity, argument size, context length, turn index, **and session history**; emits a distribution and a calibrated `P(T ≥ b)` *(done — `src/classifier.py`, `src/features.py`)*
- **Retention policy** — `τ = π(T̂, c, B, λ)`, where `λ` interpolates between trusting the prediction and the prediction-free break-even rule *(done — `src/policies.py`)*
- **Offline optimum** — per-pause clairvoyant oracle, the denominator of the empirical competitive ratio *(done; a true offline optimum over the coupled system is not computed)*
- **Prototype** — vLLM / SGLang with LMCache for the offload tier (stretch goal; the simulator alone answers the research question)

### Policy convention

`λ ∈ (0, 1)`, and **smaller `λ` means more trust in the prediction**:

| Prediction | Retention time `τ` |
|---|---|
| `T̂ ≥ B/c` (long pause predicted) | `λ·B/c` |
| `T̂ < B/c` (short pause predicted) | `B/(λc)` |

At `λ = 1` both rows collapse to the prediction-free break-even rule. This gives `(1+λ)`-consistency and `(1+1/λ)`-robustness (Purohit, Svitkina & Kumar, Theorem 2.2). Use this direction in the paper, the code, and the figures.

## Evaluation

Seven policies as interchangeable functions over identical traces:

1. Immediate eviction (current vLLM / SGLang behavior)
2. Always-retain
3. Fixed TTL
4. Prediction-free break-even TTL
5. Continuum-style TTL *(our reconstruction from the published description; not comparable to figures in the original paper)*
6. Ours (λ-policy)
7. Offline optimum

**Swept:** memory budget (abundant → scarce), concurrency, prediction error (clean → biased → shifted → tail-heavy → adversarial).

**Measured:** job completion time, p95/p99 latency, throughput, recomputed tokens, KV memory utilization, empirical competitive ratio.

**Success criterion.** A single `λ` that stays close to the offline optimum on clean predictions and does not fall far behind the best prediction-free policy on adversarial ones. If no such `λ` exists, that is a reportable result: it would mean the duration signal is not worth acting on for these workloads, which no prior work has tested.

## Workload

[TraceLab](https://arxiv.org/abs/2606.30560) — ~4,300 coding-agent sessions, ~350,000 LLM steps, ~430,000 tool calls from Claude Code and Codex. Supplemented with SWE-Bench (mini-swe-agent) and BFCL v4 runs.

## Results so far

### Week 3 — pause table and workload characterization

`week3/` builds `pauses.parquet`: 357,161 pauses, 351,497 usable. Start with
`week3/Week3_Trace_Processing_Report.pdf`. Version 2 corrected ~32,000 mismeasured Codex pauses
by crediting tools to the round that called them and starting newer Codex pauses at the model's
last output. Figures in `week3/figures/`.

### Week 4 — duration prediction

Session-level splits (2,920 train / 362 val / 384 test sessions), 311,764 supervised pauses.
Validation-selected model: `hgb_q50`.

| Model | Test log1p-MAE | Test MAE (s) | Threshold-flip rate @ B/c=1s |
|---|---:|---:|---:|
| global_median | 0.7530 | 16.829 | 38.2% |
| provider_tool_median | 0.6062 | 16.411 | 29.2% |
| log_ridge | 0.6556 | 16.495 | 31.4% |
| **hgb_q50** | **0.5441** | **16.196** | **26.4%** |

Session-paired bootstrap gain in log1p-MAE over the provider/tool median: **0.0621, 95% CI [0.0340, 0.0953]**.
Held-out quantile coverage P10/P50/P90 = 10.8% / 48.1% / 91.2%; central-80% interval = 80.4%.

A significant improvement in log error does **not** prove a systems-level advantage under a GPU memory
constraint. See `results/week4_extended/WEEK4_FINAL_REPORT.md` for tail, calibration, and threshold
sensitivity, and `week4/REAL_TRACE_SUMMARY.md` for provenance caveats.

### Weeks 6–7 — policy, simulator, prediction-quality sweep

Full write-up in **[`results/policy/REPORT.md`](results/policy/REPORT.md)**. Three findings:

**1. The signal is worth ~24%, and our predictor captures none of it.** The policy reads the
prediction through one bit — is `T̂ ≥ b`. With a perfect prediction λ=0.1 scores 1.036 against the
clairvoyant optimum, versus 1.360 for the prediction-free break-even rule — a 23.8% cost reduction.
With our actual q50 prediction it scores **1.717**, 26.2% *worse* than ignoring the prediction. Week 4 selected `hgb_q50` by
log1p-MAE, which is dominated by the 95% of pauses that are short; on the bit the policy needs it has
**22.3% recall**, and under-called long pauses outnumber correctly-called ones 3.5:1.

**Retraining on the bit itself** (`src/classifier.py`, target `P(T ≥ b)`, acting threshold *derived*
from the cost model rather than set to 0.5 — measured asymmetry **29:1**, giving `p* = 0.033`) lifts
recall to **87.0%** but drops precision to 14.6%, so it buys nothing. Precision was the binding
constraint — and the fix was a missing feature, not a better model.

**4. It was the features, not the dataset.** The Week 4 feature set described the current tool call
and never told the model what had already happened in the session. Within a session, a long pause
makes the next pause **6.15× more likely** to be long (37.5% vs a 6.1% base rate; lag-1
autocorrelation 0.396). Adding session history (`src/features.py`) raises average precision from
**0.336 → 0.519** and roughly doubles precision at the operating point. Cross-validated over all
3,667 sessions, prediction-aware retention now **significantly beats the prediction-free rule in
both cost models** (fixed +0.059, 95% CI [+0.016, +0.103]; proportional +0.050, [+0.019, +0.082]) —
reversing finding #1. The single inherited test split could not see this: its long-pause rate is
4.50% against 6.47% in train, so it is unrepresentative on exactly the quantity that matters.

Some spread is genuinely irreducible — within identical (provider, tool, tool-count,
input-size-decile) groups the p90/p10 duration ratio is still 67× — but we were nowhere near it.

**2. Open decision #2 is settled by measurement.** Under `c` fixed the break-even time spans **622×**
across requests (3.5s → 209s); under `c` proportional it is **75.0s for every request**, and
`fixed_ttl` is then literally the same policy as `break_even_ttl`. The choice decides whether a fixed
TTL is a weak or a strong baseline, and whether prediction helps at all.

**3. The large win is not the policy.** Immediate eviction — what vLLM and SGLang do today — is
**6.4× to 14.7× worse** than any retention policy across every valid configuration, and insensitive
to the memory budget because it never holds anything. Differences *among* retention policies are
1–2% by comparison. Under genuine load, **`always_retain` + LRU wins outright** — beating even the
per-pause clairvoyant oracle (72,538 s vs 74,165 s at 8× load). Voluntary eviction causes re-prefill,
re-prefill is the serialised bottleneck, and LRU evicts only when actually forced to. A policy can be
per-pause-optimal and system-suboptimal at the same time; that gap is exactly what the single-pause
cost model cannot represent.

![policy comparison](results/figures/fig1_policy_comparison.png)
![simulator](results/figures/fig4_simulator_load.png)

## Repository layout

```
agent-kv-retention/
├── src/
│   ├── costs.py              # cost model; both c-fixed and c-proportional
│   ├── policies.py           # the seven policies as interchangeable functions
│   ├── sim.py                # discrete-event simulator, LRU, re-prefill queue
│   ├── classifier.py         # P(T >= b) model + cost-derived acting threshold
│   ├── features.py           # session-history features (leakage-asserted)
│   ├── predictor.py          # prediction loading and deliberate error injection
│   ├── evaluate.py           # per-pause scoring, decomposition, bound probes
│   └── data.py               # the one place predictions join the pause table
├── experiments/
│   ├── run_single_pause.py   # per-pause scoring + 19-condition error sweep
│   ├── run_sweeps.py         # budget × concurrency grid
│   ├── run_scarce.py         # the regime where memory actually binds
│   ├── run_classifier.py     # retrain on the decision; compare all signals
│   ├── run_features.py       # feature ablation: what history is worth
│   ├── run_feature_cv.py     # 5-fold session CV; resolves significance
│   └── make_figures.py
├── tests/                    # policy, cost-model and simulator tests
├── analysis/
│   ├── dataset/              # pause_handoff.parquet — the canonical dataset
│   ├── trace_facts/          # exploratory tool-latency and session statistics
│   └── validation/           # pause extraction, audits, Week 3→4 handoff
├── week3/                    # pause table build, figures, trace-processing report
├── week4/                    # duration prediction pipeline, extended analysis, tests
├── results/
│   ├── week4_handoff/        # predictor metrics and calibration plots
│   ├── week4_extended/       # tail, calibration, threshold, bootstrap analyses
│   ├── policy/               # REPORT.md + policy and simulator result tables
│   └── figures/              # figures for the report and slides
├── docs/
│   ├── PROJECT_REPORT.md     # the full narrative report (Weeks 1–8)
│   ├── PROJECT_REPORT.pdf    # same, typeset
│   └── build_pdf.sh
└── .github/workflows/        # CI for the Week 4 extended analysis
```

## Week 9 — Measurement-driven cost sensitivity (new branch)

The experimental Week 9 calibration workflow is documented in
[docs/WEEK9_CALIBRATION.md](docs/WEEK9_CALIBRATION.md). It provides an optional
CUDA prefill timing harness, a measured-throughput summary, and a break-even
sensitivity grid across both occupancy-cost assumptions.

**Measured on an NVIDIA A100 80GB PCIe** (SeaWulf). Two runs:

| run | model | contexts | result |
|---|---|---|---|
| job 2468998 | Qwen2.5-7B fp16 | 1K–8K | 11,307 tok/s median, flat (p90/p10 1.044x) |
| job 2470268 | **Llama-3.1-8B** fp16 | **1K–64K** | 11,270 tok/s at 4K falling to **5,507 at 64K** (p90/p10 2.042x) |

Full numbers, provenance and limits:
[Llama 1K–64K](results/calibration/week9_llama31_8b_2470268/RESULTS.md) ·
[Qwen 1K–8K](results/calibration/week9_a100_2468998/RESULTS.md).

**Prefill time is not linear in context length.** Fitting
`t(n) = c + a*n + b*n^2` (R^2 = 1.000, max residual 3.85%) shows the quadratic
attention term is 7.4% of prefill time at 4K but **57.2% at 64K**. So a single
median rate — which is what `experiments/calibrate_costs.py` reports —
**understates `B` by ~2.6x at the ~122K median trace context**, and 4.3x at
236K. The same fit on the independent Qwen data agrees (2.26x). Reproduce with
`experiments/fit_prefill_scaling.py`; projections are in
`prefill_scaling_projection.csv`.

Since `b = B/c`, break-even retention times at trace-scale context are
correspondingly too short — retention is *more* attractive at long context than
the flat-rate model implies. This needs recomputing, not assuming.

`c`, the opportunity cost of GPU memory, is still **not** calibrated, so
break-even `b = B/c` remains a scenario sweep. The dataset and previous policy
results are unchanged.

## Reproducibility

Every experiment run writes its config file and the git commit hash into its results directory. Raw data stays out of git; summary CSVs and figures are committed. Predictor train/test splits are **by session**, never by individual pause — random splits leak later turns of a session into training.

```bash
# Week 4 — duration prediction
python3 -m pip install -r week4/requirements.txt
bash week4/run_week4.sh
bash week4/run_remaining.sh

# Weeks 6–8 — policy, simulator, sweeps, decision classifier
python3 -m experiments.run_single_pause
python3 -m experiments.run_sweeps
python3 -m experiments.run_scarce
python3 -m experiments.run_classifier
python3 -m experiments.run_features
python3 -m experiments.run_feature_cv
python3 -m experiments.run_final_validation
python3 -m experiments.make_figures

# Report PDF (needs pandoc + tectonic)
bash docs/build_pdf.sh

# All tests
python3 -m unittest discover -s tests -p 'test_*.py'
python3 -m unittest discover -s week4/tests -p 'test_*.py'
```

**A reproducibility caveat worth knowing.** The Week 4 pipeline is deterministic on a given machine
but not across machines: `hgb_q50` test log1p-MAE is 0.5441 as committed and 0.5450 when re-run on a
different platform. That is `HistGradientBoostingRegressor` varying with library build, not a seeding
bug. The drift is ~40× smaller than the bootstrap CI on the gain, so conclusions hold — but claims of
bit-exact reproduction from seed + SHA256 alone are too strong.

## Open decisions

1. **Offload tier.** *(open)* Our cost model is two-way (retain / evict); InferCept and Choi & Joshi
   are three-way (preserve / swap / discard). Either exclude offload explicitly and justify it, or
   extend to multi-slope ski rental. Excluding it makes current results the conservative case.
2. **Is `c` per-request?** ***(settled by measurement — both modes implemented, both reported.)***
   Under `c` fixed, `b` spans 622×; under `c` proportional, `b` is identical for every request and a
   fixed TTL becomes a strong baseline. The two modes disagree about whether prediction helps, so
   results are reported under both rather than one being assumed.
3. **`B/c` is partly calibrated.** *(`B` measured Week 9; `c` still open.)* Prefill throughput is
   now measured on an A100 80GB (11,307 tok/s, Qwen2.5-7B fp16), which fixes `B` for contexts up
   to 8K. `c`, the opportunity cost of holding GPU memory, is still an assumption, so absolute
   GPU-seconds remain non-comparable and all claims stay policy-vs-policy under one shared model.
4. **Pause-level vs request-level statistics.** *(settled.)* TraceLab's ~38 s median / ~44 min p99
   describe *complete requests*. Everything here uses pause-level numbers.

## Team

Group 9 — CSE 542 / AMS 560, Stony Brook University, Fall 2026

| Member | Owns |
|---|---|
| Hangting Lu | Formal cost model, retention policy design |
| Omkar Lashkare | Prediction, calibration, evaluation methodology |
| Brian Park | Trace processing, workload characterization |
| Zijie Shen | Simulator, baseline policies, offline optimum |
| David Mei | Hardware calibration, experiment harness, reproducibility |

## Key references

| | |
|---|---|
| Continuum / CacheTTL | [arXiv:2511.02230](https://arxiv.org/abs/2511.02230) |
| InferCept | [arXiv:2402.01869](https://arxiv.org/abs/2402.01869) |
| SAGA | [arXiv:2605.00528](https://arxiv.org/abs/2605.00528) |
| TokenCake | [arXiv:2510.18586](https://arxiv.org/abs/2510.18586) |
| Adaptive KV Retention | [arXiv:2608.30830](https://arxiv.org/abs/2608.30830) |
| ConServe | [arXiv:2606.01839](https://arxiv.org/abs/2606.01839) |
| TraceLab | [arXiv:2606.30560](https://arxiv.org/abs/2606.30560) |
| Purohit, Svitkina & Kumar | NeurIPS 2018 |
| Wei & Zhang | NeurIPS 2020 |

## License

MIT — see [LICENSE](LICENSE).
