# Integration review — December 8, 2026

Historical record: the temporary branch was initially created for group review, leaving main unchanged at that time. It has since been merged into main.

Sources: main a448bb70; validation 685b045f; week9-olashkare-paths 7f843993; david-mei-week6-work 3be2ef68 (includes Hangting_week4 85ec5f78). Week 9 initial calibration is already an ancestor of the later hardware branch. Preserve main's source, datasets and historical results; take only the actual branch-diff files from the older Week 6 branch, not its older repository snapshot. The shared README is reconciled. Updated Week 4 outputs correspond to the corrected Week 4 scripts; downstream historical outputs have not been regenerated. No new numerical results are claimed.

Review before merging into main: confirm Week 4 corrections and historical provenance; confirm the final validation and hardware findings in the 15-page report; run both unittest discovery suites; verify the independent Week 6 script's input requirements. Hardware results are separate from the uncalibrated historical simulator, and final grouped validation is separate from the old simulator's q50/q90 policy. Do not claim hardware-calibrated end-to-end performance. No full reruns requested.

## December 9 report-alignment follow-up

The 15-page final report was reviewed against this integration snapshot. The submission README now identifies final validation as primary and coupled simulation as provisional. Added a root dependency entry point, reconstructed report-figure generation and independent simulator audit instrumentation. The original audit output, original LaTeX and claimed verification logs were not available; see [final report support notes](final_report/README.md). No new experimental results, test execution or original report source were claimed in that update.

## December 10 submission documentation follow-up (US Eastern)

All member branches have been incorporated into main. The group added the original S3 diagnostic, verification and ownership tables, and removed an accidentally committed Python bytecode file. The root README now distinguishes the experimental snapshot, the reviewed source snapshot, and the final report's member-contributions page. The original report and simulator limitations remain unchanged. This is documentation alignment, not new experimental work.
