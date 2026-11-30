# Week 9 — measured A100 prefill throughput

First hardware measurement in this project. Everything in `B` previously came
from an uncalibrated constant; the prefill component is now observed.

## Provenance

| | |
|---|---|
| GPU | NVIDIA A100 80GB PCIe (node `a100-01`) |
| Driver / CUDA (driver-reported) | 610.57.04 / 13.3 |
| CPU | Intel Xeon Gold 6338 @ 2.00 GHz |
| Model | Qwen/Qwen2.5-7B, `float16`, loaded offline from scratch |
| Framework | torch 2.4.1+cu121, Python 3.12.0 |
| Slurm job | 2468998, partition `a100-long`, elapsed 00:00:39, `COMPLETED` |
| Date | 2026-11-29 |
| Method | CUDA-synchronized forward pass, `use_cache=True`, synthetic token IDs |

Repeats: 4 context lengths x (2 warmup discarded + 5 measured) = **20 measured
observations**.

**Commit-hash caveat:** `git_commit.txt` records `b1e5a58`, the commit checked
out on the node at run time. That commit was later rewritten (message-only, to
drop a co-author trailer) and is now `6727587`. The trees are identical — the
rewrite changed no file — but `b1e5a58` no longer resolves in this repository.

## Measured throughput

| context tokens | n | median prefill (s) | median tok/s | peak CUDA alloc (GiB) |
|---|---|---|---|---|
| 1,024 | 5 | 0.0920 | 11,136 | 14.59 |
| 2,048 | 5 | 0.1782 | 11,496 | 14.94 |
| 4,096 | 5 | 0.3578 | 11,446 | 15.64 |
| 8,192 | 5 | 0.7407 | 11,060 | 17.05 |

Overall: **median 11,307 tok/s**, p10 11,059, p90 11,501, min 11,025, max
11,597. The p90/p10 spread is **1.044x** — prefill rate is essentially flat
across this context range and highly repeatable, so a single median rate is a
defensible summary **over 1K–8K**.

> **Superseded on this point.** A later run measured Llama-3.1-8B out to 64K
> tokens and found throughput falls 2.05x from its 4K peak (p90/p10 = 2.042x).
> The flat rate here is an artifact of stopping at 8K, not a property of the
> hardware, and it must not be extrapolated: doing so understates `B` at the
> ~122K trace median by ~2.3–2.6x. See
> [`../week9_llama31_8b_2470268/RESULTS.md`](../week9_llama31_8b_2470268/RESULTS.md).

Peak allocated VRAM includes model weights and activations. It is **not**
isolated KV-cache bytes, so it does not establish KV capacity.

## What this does and does not calibrate

Measured throughput gives the recompute term:

```
B(context) = context_tokens / 11,307 tok/s
```

| context | modeled B (s) |
|---|---|
| 1,024 | 0.091 |
| 2,048 | 0.181 |
| 4,096 | 0.362 |
| 8,192 | 0.725 |

Break-even retention `b = B/c` still depends on `c`, which this run does
**not** measure. Under the two documented assumptions (see
`break_even_scenarios.csv` for the full sweep over `c0` and KV budget):

- **fixed** `c = c0`: `b` scales with context. At `c0 = 0.1`, `b` runs 0.91 s
  (1K ctx) to 7.25 s (8K ctx).
- **proportional** `c = c0 * context / budget`: context cancels, so `b` is
  constant per `(c0, budget)` pair — 265.3 s at `c0 = 0.1`, budget 300K tokens.

Still uncalibrated: `c` (memory opportunity cost), the queueing penalty (held
at 0 here), concurrent-request interference, and isolated KV memory demand.

## Limits to carry into any claim

1. **This is Qwen2.5-7B, not Llama 3.1.** Report it as Qwen. It is also a 7B
   model; a larger model prefills slower per token.
2. **8,192 tokens is the measured ceiling**, far below the ~122K median
   context of the held-out traces. Trace-scale `B` is extrapolation under an
   assumed-linear rate, not measurement. The flat 1.044x spread supports
   linearity *within* 1K–8K only.
3. **Single GPU, no serving load.** No queueing, no competing requests, no
   batching — a real server contends for the same SMs and memory bandwidth.
4. Absolute GPU-seconds remain non-comparable to other hardware; policy
   comparisons under one shared cost model are still the valid unit of claim.

## Files

- `prefill_measurements.csv` — 20 per-run observations
- `prefill_measurements.json` — benchmark metadata and method
- `break_even_scenarios.csv` — modeled `B`, `c`, `b` sensitivity sweep
- `calibration_manifest.json` — throughput summary and stated assumptions
- `slurm_stdout.txt` — full job log including node and environment identity
- `gpu_identity.txt`, `python_packages.txt`, `git_commit.txt` — provenance
