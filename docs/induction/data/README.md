# Induction-head result data (not yet committed)

The report's Figures 3, 5, 6 and 7 are drawn from files that were produced on the cloud machine that trained the
induction-head models and were never committed (`results/` is gitignored). Only the rendered figures
(`docs/final/attribution_windows.*`, `students_main*.*`, `transfer_report.*`, `bsched_cheap.*`) are tracked.

To make those figures reproducible from a fresh clone, run on the machine that holds `results/text/`:

    scripts/export_induction_results.sh            # copies metrics/summaries/importance scores here (a few MB)
    git add docs/induction/data && git commit

then `make figures` regenerates the four figures from this directory. See `REPRODUCIBILITY.md`, section "Known gaps".
