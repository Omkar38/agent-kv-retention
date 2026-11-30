# Week 9 — Llama-3.1-8B prefill, measured to 64K context

Supersedes the Qwen 1K–8K run
([`../week9_a100_2468998/RESULTS.md`](../week9_a100_2468998/RESULTS.md)) on both
counts that limited it: the model is now the one the cost model is meant to
describe, and the sweep reaches 64K instead of 8K.

**The headline is a negative result about our own method:** prefill time is
*not* linear in context length, so the single-median-rate `B` that
`experiments/calibrate_costs.py` reports understates recompute cost at
trace-scale contexts by roughly **2.6x**.

## Provenance

| | |
|---|---|
| GPU | NVIDIA A100 80GB PCIe (node `a100-01`) |
| CPU | Intel Xeon Gold 6338 @ 2.00 GHz |
| Model | `meta-llama/Llama-3.1-8B` — 32 layers, 8 KV heads (GQA), vocab 128,256, `max_position_embeddings` 131,072 |
| Compute dtype | `float16` (see caveat 1) |
| Framework | torch 2.4.1+cu121, transformers 4.57.6, Python 3.12.0 |
| Attention | `sdpa` |
| LM head | **final position only** (`logits_to_keep=1`) — see caveat 2 |
| Slurm job | 2470268, partition `a100-long`, elapsed 00:02:48, `COMPLETED` |
| Repeats | 5 contexts x (2 warmup discarded + 5 measured) = **25 observations** |

No context length was skipped; 64K fit in 80 GB without OOM.

## Measured

| context tokens | median prefill | median tok/s | s/token | peak CUDA alloc |
|---|---|---|---|---|
| 1,024 | 0.0940 s | 10,893 | 91.8 µs | 15.20 GiB |
| 4,096 | 0.3635 s | 11,270 | 88.7 µs | 15.92 GiB |
| 16,384 | 1.7134 s | 9,562 | 104.6 µs | 18.79 GiB |
| 32,768 | 4.2538 s | 7,703 | 129.8 µs | 22.61 GiB |
| 65,536 | 11.9011 s | 5,507 | 181.6 µs | 30.25 GiB |

Throughput peaks at 4K and then **falls by 2.05x** out to 64K. Rate spread
across the sweep is **p90/p10 = 2.042x**, against 1.044x over 1K–8K. The flat
rate was never a property of the hardware — it was an artifact of only
measuring short contexts.

The dip from 4K to 1K is fixed per-call overhead (16.7 ms constant term), not a
scaling effect.

## Scaling fit

`experiments/fit_prefill_scaling.py` fits constant + linear + quadratic, the
quadratic term being attention:

```
t(n) = 1.6677e-02 + 7.7427e-05 * n + 1.5855e-09 * n^2      R^2 = 1.000000
                                                  max relative residual 3.85%
```

Attention's share of prefill time:

| context | quadratic share |
|---|---|
| 1,024 | 1.7 % |
| 4,096 | 7.4 % |
| 16,384 | 24.9 % |
| 32,768 | 40.0 % |
| 65,536 | **57.2 %** |
| 122,065 | 71.4 % *(projected)* |

This is why a single rate fails: at 4K, attention is a rounding error and
`B ∝ n` is fine; by 64K it is the majority of the work.

## Consequence for `B`

`break_even_scenarios.csv` in this directory uses the flat median rate
(9,562 tok/s) and therefore **understates `B` at long contexts**. Magnitudes,
from `prefill_scaling_projection.csv`:

| context | flat-rate `B` | fitted `B` | understated by |
|---|---|---|---|
| 32,768 | 3.43 s | 4.26 s | 1.24x |
| 65,536 | 6.85 s | 11.90 s | 1.74x |
| **122,065** (trace median) | 12.77 s | **33.09 s** | **2.59x** |
| 236,575 | 24.74 s | 107.07 s | 4.33x |

Independent cross-check: running the same fit on the *Qwen* 1K–8K data gives
2.26x understatement at 122,065 tokens. Two different models, two independent
sweeps, same direction and similar magnitude. The Qwen estimate is the weaker
of the two — its quadratic coefficient is identified over only an 8x span of
`n`, versus 64x here.

Because `b = B/c`, every break-even retention time at trace-scale context is
correspondingly too short. Retaining a cache is *more* attractive at long
context than the flat-rate model implies, which pushes in the same direction as
the project's main claim rather than against it — but it should be recomputed,
not assumed.

## Caveats

1. **Compute dtype is `float16`, but Llama-3.1-8B ships `bfloat16`.** On A100
   tensor cores both run at the same rate, so timings should transfer, and fp16
   matches the earlier Qwen run. Numerics were not validated — this measures
   time, not output quality.
2. **The LM head covers only the final position here, versus every position in
   the Qwen run.** That makes the two runs' absolute timings not strictly
   comparable. `last` is the more faithful choice (a serving engine computes
   logits for one position during prefill) and it is what makes 64K fit in
   memory. At 8K the full-head variant added roughly 2% of prefill time, so the
   confound is small but real — it is not the source of the 2x throughput
   decline, which is attention.
3. **The quadratic form is motivated, not validated beyond 64K.** Projections
   to 122K and 236K are extrapolation. Real engines at those lengths may switch
   kernels, page KV, or chunk prefill, none of which this captures.
4. **Still no `c`.** Memory opportunity cost, queueing, concurrent-request
   interference and isolated KV-byte demand remain uncalibrated. Peak allocated
   VRAM includes weights and activations.
5. **Single GPU, no serving load.** No batching, no competing requests.

## Files

- `prefill_measurements.csv` / `.json` — 25 observations + method metadata
- `prefill_scaling_projection.csv` — flat-rate vs fitted `B` per context
- `prefill_scaling_fit.json` — fitted coefficients, `R^2`, residual, caveats
- `break_even_scenarios.csv` — sweep over `c0` and KV budget (**flat-rate `B`**)
- `calibration_manifest.json` — throughput summary and stated assumptions
- `slurm_stdout.txt` — node identity, environment, per-run timings
- `gpu_identity.txt`, `python_packages.txt`, `git_commit.txt` — provenance
