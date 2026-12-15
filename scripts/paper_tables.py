"""Build the DASS-RC result tables directly from saved test predictions (CPU only).

Every number comes from `results_<run_tag>/predictions/<model>__<method>_k3__s<seed>.npz`, written once per
(model, method, seed) by `dass rc-train`. Each file holds the real-only validation and test labels/probabilities
(`y_val`, `p_val`, `y_test`, `p_test`) of the checkpoint selected on validation PR-AUC.

Outputs (written to --out):
  per_seed_metrics.csv   one row per (dataset, model, method, seed): AP (= PR-AUC, sklearn average precision),
                         ROC-AUC, Sens@Spec90 / Sens@Spec95 (threshold-free, from the test ROC curve) and
                         threshold metrics at the validation max-MCC threshold (`evaluation.threshold_rule`).
  summary.csv            mean and SD over seeds.
  paired_bootstrap.csv   paired, class-stratified bootstrap of ΔAP and ΔROC-AUC on seed-ensembled predictions
                         (mean probability over the seeds; only cells with every seed present), 95 % CI,
                         two-sided p, Holm adjustment within each (dataset, model, metric) family.

    python scripts/paper_tables.py --root /data/honghanh/results --out results_tables/
    python scripts/paper_tables.py --datasets ISIC --methods B0_imbalanced A0_random A6_dass_rc

ResNet50 results come from the `_bnfz` runs (frozen BatchNorm, `classifier.bn_freeze=true`), the only ResNet50
configuration reported (docs/METHOD_RC.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from dass.evaluation.classification import binary_metrics, max_mcc_threshold
from dass.evaluation.statistics import holm_adjust, paired_bootstrap_auc

RUNS = {"ISIC": "ISIC2016/results_isic_rc1", "RSNA": "RSNA/results_rsna_rc1", "PCam": "PCam/results_pcam_rc1"}
MODELS = {"ResNet50": "_bnfz", "ConvNeXtTiny": "", "SwinT": ""}     # run-dir suffix per backbone
SEEDS = (2026, 2027, 2028)
METHODS = ("B0_imbalanced", "B2_ros", "BF_focal", "BL_logit_adj", "A00_random_raw", "A0_random", "A1_tmu",
           "A2_rdc", "A3_tmu_poolcov", "A4_maxmargin_rdc", "A6_dass_rc")
COMPARISONS = (("A6_dass_rc", "A0_random"),        # primary question: selection vs. random from the same pool
               ("A6_dass_rc", "A00_random_raw"),   # filtering + selection vs. raw pool
               ("A0_random", "A00_random_raw"),    # filtering only
               ("A6_dass_rc", "B0_imbalanced"), ("A6_dass_rc", "B2_ros"),
               ("A6_dass_rc", "BF_focal"), ("A6_dass_rc", "BL_logit_adj"))


def sens_at_spec(y: np.ndarray, p: np.ndarray, spec: float) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= 1.0 - spec].max())


def load(root: Path, ds: str, model: str, method: str, seed: int) -> dict | None:
    f = root / f"{RUNS[ds]}{MODELS[model]}" / "predictions" / f"{model}__{method}_k3__s{seed}.npz"
    if not f.exists():
        return None
    with np.load(f, allow_pickle=True) as d:
        return {k: d[k] for k in ("y_val", "p_val", "y_test", "p_test")} | {"file": str(f.relative_to(root))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"), help="parent of the run folders")
    ap.add_argument("--out", type=Path, default=Path("results_tables"))
    ap.add_argument("--datasets", nargs="+", default=list(RUNS))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=2026)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, ens = [], {}
    for ds in args.datasets:
        for model in args.models:
            for method in args.methods:
                preds = [(s, load(args.root, ds, model, method, s)) for s in SEEDS]
                preds = [(s, d) for s, d in preds if d is not None]
                for s, d in preds:
                    y, p = d["y_test"], d["p_test"]
                    thr = max_mcc_threshold(d["y_val"], d["p_val"])
                    m = binary_metrics(y, p, thr)
                    rows.append({"dataset": ds, "model": model, "method": method, "seed": s,
                                 "ap": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
                                 "sens_at_spec90": sens_at_spec(y, p, 0.90), "sens_at_spec95": sens_at_spec(y, p, 0.95),
                                 "val_mcc_threshold": thr, "sensitivity": m["sensitivity"],
                                 "specificity": m["specificity"], "mcc": m["mcc"], "f1": m["f1"],
                                 "balanced_accuracy": m["balanced_accuracy"], "file": d["file"]})
                if len(preds) == len(SEEDS):
                    y = preds[0][1]["y_test"]
                    if any(not np.array_equal(y, d["y_test"]) for _, d in preds):
                        raise RuntimeError(f"{ds}/{model}/{method}: test labels differ between seeds")
                    ens[(ds, model, method)] = (y, np.mean([d["p_test"] for _, d in preds], axis=0))
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(args.out / "per_seed_metrics.csv", index=False)
    metrics = ["ap", "roc_auc", "sens_at_spec90", "sens_at_spec95", "sensitivity", "specificity", "mcc", "f1"]
    g = per_seed.groupby(["dataset", "model", "method"], sort=False)
    summary = g[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.insert(0, "n_seeds", g.size())
    summary.reset_index().to_csv(args.out / "summary.csv", index=False)

    cmp_rows = []
    for ds in args.datasets:
        for model in args.models:
            for metric in ("pr_auc", "roc_auc"):
                fam = []
                for a, b in COMPARISONS:
                    if (ds, model, a) not in ens or (ds, model, b) not in ens:
                        continue
                    y, pa = ens[(ds, model, a)]
                    _, pb = ens[(ds, model, b)]
                    d, lo, hi, p = paired_bootstrap_auc(y, pa, pb, args.n_boot, args.boot_seed, metric)
                    fam.append({"dataset": ds, "model": model, "metric": "ap" if metric == "pr_auc" else metric,
                                "comparison": f"{a} vs {b}", "delta": d, "ci_low": lo, "ci_high": hi, "p": p})
                for r, ph in zip(fam, holm_adjust([r["p"] for r in fam])):
                    r["p_holm"] = ph
                cmp_rows += fam
    pd.DataFrame(cmp_rows).to_csv(args.out / "paired_bootstrap.csv", index=False)

    pd.set_option("display.width", 200)
    print(summary["ap_mean"].unstack("method").round(3).reindex(columns=[m for m in args.methods
                                                                         if m in set(per_seed.method)]).to_string())
    print(f"\nwritten: {args.out}/per_seed_metrics.csv, summary.csv, paired_bootstrap.csv")


if __name__ == "__main__":
    main()
