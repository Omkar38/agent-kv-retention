# Simulator audit: evicted sessions re-admitted without re-prefill

**Diagnostic only.** This folder does not change `src/sim.py` or any committed result.
It was run on `main` at `a448bb7`, the commit behind the presented simulator numbers.

## What happens in `src/sim.py`

- On a cache miss, `_resume` computes when the serialized re-prefill will finish
  (`now = begin + prefill_s`, which can be far ahead of the current event because
  re-prefill is serialized), but calls `_admit` right away, in event order.
- Until that session's next `_DECODE_END`, it holds KV memory without being paused.
  The same holds during the 0.5 s decode after a cache hit.
- `_lru_victim` picks from every resident session and does not check whether it is
  paused, although the `_admit` docstring says an actively decoding session is not
  evictable. So these sessions get evicted.
- At the session's next `_begin_pause`, `_admit` puts its cache back with no
  re-prefill time and no recomputed tokens charged.

## Measurement

Configuration of `experiments/run_scarce.py`: 600K-token budget, 8 replicas,
`arrival_scale` 2000, `c_mode="fixed"`.

- **orig**: the unchanged simulator, with counters only.
- **charge**: same victims, but a session evicted while not paused pays a serialized
  re-prefill of its context before its next tool call, as a preempted request would.

| policy | mean JCT, orig (s) | evictions on non-paused sessions | uncharged / charged recompute tokens | mean JCT, charge (s) |
|---|---:|---:|---:|---:|
| always-retain + LRU | 72,538 | 57.5% | 1.22 | 1,166,495 |
| fixed TTL (36 s) | 73,915 | 57.4% | 1.22 | 1,167,210 |
| clairvoyant (per pause) | 74,165 | 57.4% | 1.22 | 1,165,299 |
| break-even TTL | 74,941 | 57.2% | 1.22 | 1,167,402 |
| lambda 0.5, q90 | 75,452 | 56.9% | 1.22 | 1,166,737 |
| Continuum-style | 92,114 | 55.6% | 1.17 | 1,166,642 |
| immediate eviction | 580,300 | 49.8% | 1.00 | 1,167,685 |

Full numbers: `decode_eviction_diagnostic.csv`.

## Reading

- The six prediction-free rows reproduce `results/policy/scarce.csv` exactly.
  Lambda 0.5 / q90 gives 75,452 s against 75,281 s committed, because the Week 4
  predictions were regenerated on another machine (the cross-platform drift the
  main README already notes).
- In every policy, about half or more of the evictions hit a session that was not
  paused. The recompute those sessions skip is 1.0 to 1.2 times the recompute that
  was charged.
- With that recompute charged, all seven policies land between 1.165M and 1.168M s
  mean JCT, within 0.2% of each other. At this load the system thrashes and the
  retention policy stops mattering.
- Neither column is the right number. A faithful fix makes re-prefill completion its
  own event and makes admissions wait when they cannot fit without evicting active
  work. That changes the multi-request results, so it is left until after the report.
- The script also has a `fix` mode (never evict a session that is not paused). It is
  not meaningful as it stands: with the soft budget, the pool then grew to 166 times
  its size.

## What is affected

- **Affected:** results from `src/sim.py`, i.e. `experiments/run_scarce.py` (report
  section 4.7, `fig4_simulator_load.png`, the slide's "18.3% lower mean JCT" and
  "LRU + always-retain wins"). `experiments/run_sweeps.py` uses the same simulator
  and was not re-measured here.
- **Not affected:** single-pause cost results, the final grouped validation, the
  theory, and the Week 9 prefill measurements. None of them import `src/sim.py`.
  The separate Week 6 simulator (`week6_simulatory.py`) was not examined.

## Reproduce

```bash
python3 -m pip install -r week4/requirements.txt
bash week4/run_week4.sh   # writes results/week4_handoff/predictions_test.csv
python3 analysis/simulator_audit/diag_decode_evict.py . orig always_retain_lru
python3 analysis/simulator_audit/diag_decode_evict.py . charge always_retain_lru
```

Policies: `always_retain_lru`, `fixed_ttl`, `clairvoyant_per_pause`,
`break_even_ttl`, `lambda_0.5_q90`, `continuum_style`, `immediate_evict`.
Each run takes about 1.5 to 2 minutes.
