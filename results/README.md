# Result snapshots

Each subfolder is a snapshot written by `scripts/paper_tables.py` from the prediction files of the DASS-RC runs
(`results_<run_tag>[_bnfz]/predictions/*.npz`), named `<date>_<commit>`. The files are regenerated, never edited by hand.

| File | Content |
|---|---|
| `per_seed_metrics.csv` | one row per dataset × backbone × method × seed; column `file` = source prediction file (relative to the results root) |
| `summary.csv` | mean and SD over seeds, with `n_seeds` |
| `paired_bootstrap.csv` | ΔAP / ΔROC-AUC on seed-ensembled predictions, 95 % CI, p, Holm-adjusted p (only cells with all 3 seeds) |

A snapshot taken while experiments are still running is marked as **partial** in its `SNAPSHOT.txt`.

Column schema: from 2026-12-16, threshold-dependent metrics carry a suffix, `_valmcc` (validation max-MCC threshold,
column `thr_valmcc`) or `_t05` (fixed 0.5), and precision and balanced accuracy were added. Earlier snapshots
(e.g. `2026-12-15_1f19844`) use the old unsuffixed names (`sensitivity`, `mcc`, `val_mcc_threshold`, ...), which
correspond to `_valmcc`.
