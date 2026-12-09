# Final presentation: validated claims and remaining checks (November 29)

## Theory (single pause)

Let T >= 0 be the unknown duration, B > 0 the eviction penalty, and c > 0 the constant occupancy charge during this pause. Let b=B/c and 0 < lambda <= 1. The cost is C(tau,T)=c min(T,tau)+B 1[T>tau]. The offline optimum is min(cT,B): hold throughout if T<=b, otherwise evict immediately.

Adapt the deterministic learning-augmented ski-rental algorithm of Purohit, Svitkina and Kumar (NeurIPS 2018): predict whether T>=b; use tau=lambda*b for predicted long, and tau=b/lambda otherwise.

Consistency: if the bit is correct and T<b, tau>=b and C=cT=OPT. If T>=b, C<=B+c lambda b=(1+lambda)B=(1+lambda)OPT. Thus correct predictions give (1+lambda)-consistency.

Robustness: for T>=b, tau<=b/lambda so C<=B+c b/lambda=(1+1/lambda)OPT. For T<b, either T<=tau (ratio 1) or T>tau>=lambda*b, giving C=c tau+B<=cT+B<=(1+1/lambda)cT. For T=0 both costs are zero; state the guarantee as a cost inequality, not a ratio. These guarantees apply per pause, with fixed positive B,c; they do not bound multi-request completion time, forced evictions, or hardware latency. At lambda=1 the policy is break-even. The algorithm itself is prior work; the application, prediction evaluation and systems limitations are our contribution.

## Presentation-ready historical evidence

These are already committed results, not new measurements on this branch:

- Canonical categorized dataset: 357,161 rows; 351,497 usable pauses in the Week 3 report. The supervised subset has 311,764 rows. See dataset guide and feature_cv.csv (3,666 scored sessions in that CSV, not 3,667).
- Prior perfect-prediction experiment: 1.036 normalized cost vs 1.360 break-even (23.8% less); median-duration predictor instead 1.717. These are model costs, not physical GPU latency.
- Prior scarce simulation, 600k tokens, 8x replicated sessions: always-retain/LRU 72,538 s; break-even 74,941 s; lambda/q90 75,281 s; reconstructed Continuum 92,114 s; immediate eviction 580,300 s. Our lambda policy is about 18.3% below that reconstruction, but does not win overall. 3.2% oversized admissions; synthetic load replication and uncalibrated parameters limit interpretation.
- Existing feature CV results (4.02% and 3.49% relative modeled-cost gains) are exploratory: the pooled outer results selected lambda and included threshold-selection rows. Do not present those gains or their confidence intervals as confirmatory.
- Session-history ranking improvements are useful evidence, distinct from policy cost improvement.

## New validation code

Run from repository root after installing existing dependencies and preparing canonical data:

    python3 -m unittest discover -s tests -p 'test_*.py'
    python3 -m experiments.run_final_validation

The new experiment jointly tunes lambda and probability threshold only on inner held-out sessions, calibrates within the fit partition, and scores disjoint outer sessions. It adds full-timeout and actual-hold empirical CDF baselines using exact empirical mass at bounded candidate TTLs. Both are objective-level reconstructions under shared modeled costs, not reproduction of Continuum's entire system. Results go in results/final_validation/; old CSVs are preserved. Bootstrap intervals condition on fitted folds and do not include retraining uncertainty.

## Executed validation results (committed November 29)

The experiment subsequently completed; see [summary.csv](../results/final_validation/summary.csv), [fold_selection.csv](../results/final_validation/fold_selection.csv) and [paired_bootstrap.csv](../results/final_validation/paired_bootstrap.csv). With session history, normalized cost fell from 1.4814 to 1.4301 (3.47% improvement) under fixed c and from 1.4185 to 1.3489 (4.91%) under proportional c. Paired differences favoring history over break-even are 0.0513 [0.0123, 0.0906] and 0.0697 [0.0465, 0.0930]. The actual-hold empirical TTL is better under fixed c; under proportional c the difference is not statistically significant. These are modeled costs and bootstrap intervals conditional on fitted folds.

Week 9 hardware measurements are now available separately. They have not been incorporated into these policy experiments. The historical simulator uses q50/q90, not history, and its accounting defects make its system-level results provisional. See [final report support and audit status](final_report/README.md).

## Three slides

1. Gap and objectives: unknown tool-pause durations; bounded prediction-aware retention.
2. Deliverables: data, prediction, implemented policy, simulator, experiments, validation status.
3. Theory, actual comparative evidence, and limits: perfect-signal gains, prediction-quality sensitivity, simulated baseline comparison, and LRU winning in the tested scarce regime. Replace exploratory CV numbers only with verified new output.
