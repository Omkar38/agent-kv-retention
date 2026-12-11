# Final report support and provenance

The separately supplied final report (AgentKV_Group9_Final_Report_with_Contributions.pdf; 15 research-report pages plus one member-contributions page) describes results at integration snapshot 66f16da. The final grouped CV CSVs, fold selections, bootstrap results, historical ablations and A100 measurements are present in this repository. The original report author's LaTeX source, exact figure script, full Section 9 audit script/output and complete reproduction logs were not available in the reviewed files. A separate original S3 diagnostic and CSV are now committed in [analysis/simulator_audit/](../../analysis/simulator_audit/README.md). The PDF is submitted separately.

The added make_figures.py reconstructs Figures 2–3 from committed CSV/JSON; it does not claim pixel-identical reproduction. The added experiments/audit_simulator.py independently instruments the historical simulator. It is not the original audit and was not run as part of this update. Do not cite it as proof of the report's exact audit percentages until its output and the original audit records are checked.

## Report §9 claims (reported in the PDF, not independently verified here)

The committed [S3 diagnostic CSV](../../analysis/simulator_audit/decode_eviction_diagnostic.csv) independently documents the non-paused eviction problem at 600K tokens / 8 replicas / arrival scale 2000. It reports approximately 50–58% of evictions on non-paused sessions and convergence of the seven tested policies within roughly 0.2% after charging previously omitted re-prefill. These are diagnostic outcomes, not corrected system performance, and their scope and definitions differ from the PDF's full S1–S3 audit. The root README records the group's December 9 rerun and test summary; it does not supply complete original execution logs.

- S1: 44–46% of forced evictions unnecessary because admission counts a resident session's full context rather than growth.
- S2: 93–100% of misses queued, mean waits reported as 434–442 s at 1× and 3,929–3,984 s at 8×.
- S3: 54–59% of forced evictions affect decoding sessions, whose next pause can regain the cache without paying re-prefill.
- The historical simulator remains provisional. The new audit uses explicit definitions and writes separate outputs; it does not repair the simulator. The original audit may use different definitions/configurations.
- The group reports 59 + 12 passing tests; the root README records the later CPU rerun comparisons, including small cross-platform differences. The full original execution logs are not bundled.

## Commands

See the root README for installation and execution. Reconstruct figures using:
```bash
python3 docs/final_report/make_figures.py . docs/final_report/figures
```

For the independent audit (CPU, requires regenerated Week 4 predictions):
```bash
bash week4/run_week4.sh
python3 -m experiments.audit_simulator
```

Outputs are written to results/simulator_audit_reconstructed/. The reported Table 6 and Figure 2 source data are results/final_validation/summary.csv and paired_bootstrap.csv. Figure 3 uses the two committed prefill_measurements.csv files and the Llama fit JSON. Preserve original results; do not overwrite old manifests to suggest new runs occurred.

## Report author follow-up

The original LaTeX source and full original S1–S3 audit artifacts are not bundled. The report's source-availability statement should distinguish the supplied reconstructed scripts from the original ones. The integrated work is now on main; use the frozen submission commit URL and retain the experimental snapshot citation. The course's 15-page limit still applies unless the instructor explicitly exempts the contribution page.
