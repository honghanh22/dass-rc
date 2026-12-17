"""Build the DASS-RC result tables directly from saved test predictions (CPU only).

Every number comes from `results_<run_tag>/predictions/<model>__<method>_k3__s<seed>.npz`, written once per
(model, method, seed) by `dass rc-train`. Each file holds the real-only validation and test labels/probabilities
(`y_val`, `p_val`, `y_test`, `p_test`) of the checkpoint selected on validation PR-AUC.

Outputs (written to --out):
  per_seed_metrics.csv   one row per (dataset, model, method, seed): AP (= PR-AUC, sklearn average precision),
                         ROC-AUC, Sens@Spec90 / Sens@Spec95 (threshold-free, from the test ROC curve) and
                         threshold metrics (Sens, Spec, Precision, F1, BAcc, MCC) side by side at two thresholds:
                         `*_t05` = fixed 0.5, `*_valmcc` = max-MCC threshold chosen on validation only
                         (`thr_valmcc`) and applied unchanged to test.
  summary.csv            mean and SD over seeds.
  inputs.csv             every input prediction file with sha1, code_version and stored provenance fields.
  paired_bootstrap.csv   paired, class-stratified bootstrap of ΔAP and ΔROC-AUC on seed-ensembled predictions
                         (mean probability over the seeds; only cells with every seed present), 95 % CI,
                         two-sided p (p = 0 means p < 1/n_boot), Holm adjustment within each
                         (dataset, model, metric, family); families in FAMILIES (METHOD_RC §4).

    python scripts/paper_tables.py --root /data/honghanh/results --out results_tables/
    python scripts/paper_tables.py --datasets ISIC --methods B0_imbalanced A0_random A6_dass_rc

ResNet50 results come from the `_bnfz` runs (frozen BatchNorm, `classifier.bn_freeze=true`), the only ResNet50
configuration reported (docs/METHOD_RC.md).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from dass.evaluation.classification import THRESHOLD_METRICS, metrics_at_two_thresholds, sens_at_spec
from dass.evaluation.statistics import holm_adjust, paired_bootstrap_auc

RUNS = {"ISIC": "ISIC2016/results_isic_rc1", "RSNA": "RSNA/results_rsna_rc1", "PCam": "PCam/results_pcam_rc1"}
MODELS = {"ResNet50": "_bnfz", "ConvNeXtTiny": "", "SwinT": ""}     # run-dir suffix per backbone
SEEDS = (2026, 2027, 2028)
METHODS = ("B0_imbalanced", "B2_ros", "BF_focal", "BL_logit_adj", "A00_random_raw", "A0_random", "A1_tmu",
           "A2_rdc", "A3_tmu_poolcov", "A4_maxmargin_rdc", "A6_dass_rc")
# Holm families (docs/METHOD_RC.md §4, §5.4, §5.4l): Holm is applied separately within each
# (dataset, model, metric, family). A family is never shrunk silently: a missing arm raises an error.
FAMILIES = {
    "primary_rq": (("A6_dass_rc", "A1_tmu"),            # RQ1: + RDC over TMU alone
                   ("A6_dass_rc", "A3_tmu_poolcov"),    # RQ2: real-data vs. pool reference for coverage
                   ("A6_dass_rc", "A4_maxmargin_rdc")),  # RQ3: target margin vs. max margin
    "baselines": (("A6_dass_rc", "A0_random"),          # selection vs. random from the same pool
                  ("A6_dass_rc", "B0_imbalanced"), ("A6_dass_rc", "B2_ros"),
                  ("A6_dass_rc", "BF_focal"), ("A6_dass_rc", "BL_logit_adj")),
    "post_hoc_a00": (("A6_dass_rc", "A00_random_raw"),  # filtering + selection vs. raw pool
                     ("A0_random", "A00_random_raw")),   # filtering only
}


def load(root: Path, ds: str, model: str, method: str, seed: int) -> dict | None:
    f = root / f"{RUNS[ds]}{MODELS[model]}" / "predictions" / f"{model}__{method}_k3__s{seed}.npz"
    if not f.exists():
        return None
    with np.load(f, allow_pickle=True) as d:
        stored = {k: str(d[k]) for k in ("model", "method", "seed") if k in d.files}
        if stored != {"model": model, "method": method, "seed": str(seed)}:
            raise RuntimeError(f"{f}: metadata {stored} does not match the file name")
        out = {k: d[k] for k in ("y_val", "p_val", "y_test", "p_test")}
        out["test_files"] = np.array([str(x) for x in d["test_files"]])
        prov = {k: str(d[k]) for k in ("code_version", "bn_freeze", "selection_sha1", "loss", "sampler")
                if k in d.files}
    return out | {"file": str(f.relative_to(root)), "sha1": hashlib.sha1(f.read_bytes()).hexdigest(), **prov}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"), help="parent of the run folders")
    ap.add_argument("--out", type=Path, default=Path("results_tables"))
    ap.add_argument("--datasets", nargs="+", default=list(RUNS))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=2026)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="skip missing prediction files instead of failing (partial snapshot)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, ens, inputs = [], {}, []
    for ds in args.datasets:
        ref_files = None
        for model in args.models:
            for method in args.methods:
                preds = [(s, load(args.root, ds, model, method, s)) for s in SEEDS]
                missing = [s for s, d in preds if d is None]
                if missing and not args.allow_incomplete:
                    raise RuntimeError(f"{ds}/{model}/{method}: missing seeds {missing} (use --allow-incomplete)")
                preds = [(s, d) for s, d in preds if d is not None]
                for s, d in preds:   # mọi lần chạy của một bộ dữ liệu phải dự đoán cùng ảnh test, cùng thứ tự
                    if ref_files is None:
                        ref_files = d["test_files"]
                    elif not np.array_equal(ref_files, d["test_files"]):
                        raise RuntimeError(f"{d['file']}: test files / order differ from other runs of {ds}")
                    inputs.append({"dataset": ds, "model": model, "method": method, "seed": s,
                                   **{k: d.get(k, "") for k in ("file", "sha1", "code_version", "bn_freeze",
                                                                "selection_sha1", "loss", "sampler")}})
                for s, d in preds:
                    y, p = d["y_test"], d["p_test"]
                    m = metrics_at_two_thresholds(d["y_val"], d["p_val"], y, p)
                    rows.append({"dataset": ds, "model": model, "method": method, "seed": s,
                                 "ap": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
                                 "sens_at_spec90": sens_at_spec(y, p, 0.90), "sens_at_spec95": sens_at_spec(y, p, 0.95),
                                 **m, "file": d["file"]})
                if len(preds) == len(SEEDS):
                    y = preds[0][1]["y_test"]
                    if any(not np.array_equal(y, d["y_test"]) for _, d in preds):
                        raise RuntimeError(f"{ds}/{model}/{method}: test labels differ between seeds")
                    ens[(ds, model, method)] = (y, np.mean([d["p_test"] for _, d in preds], axis=0))
    pd.DataFrame(inputs).to_csv(args.out / "inputs.csv", index=False)   # sha1 + provenance của từng file đầu vào
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(args.out / "per_seed_metrics.csv", index=False)
    metrics = ["ap", "roc_auc", "sens_at_spec90", "sens_at_spec95"] + [
        f"{k}_{s}" for s in ("t05", "valmcc") for k in THRESHOLD_METRICS]
    g = per_seed.groupby(["dataset", "model", "method"], sort=False)
    summary = g[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.insert(0, "n_seeds", g.size())
    summary.reset_index().to_csv(args.out / "summary.csv", index=False)

    cmp_rows = []
    for ds in args.datasets:
        for model in args.models:
            for metric in ("pr_auc", "roc_auc"):
                for family, pairs in FAMILIES.items():
                    pairs = [(a, b) for a, b in pairs if a in args.methods and b in args.methods]
                    missing = [m for ab in pairs for m in ab if (ds, model, m) not in ens]
                    if missing:
                        raise RuntimeError(f"{ds}/{model} family {family}: incomplete arms {sorted(set(missing))}")
                    fam = []
                    for a, b in pairs:
                        y, pa = ens[(ds, model, a)]
                        yb, pb = ens[(ds, model, b)]
                        if not np.array_equal(y, yb):
                            raise RuntimeError(f"{ds}/{model}: test labels differ between {a} and {b}")
                        d, lo, hi, p = paired_bootstrap_auc(y, pa, pb, args.n_boot, args.boot_seed, metric)
                        fam.append({"dataset": ds, "model": model, "metric": "ap" if metric == "pr_auc" else metric,
                                    "family": family, "comparison": f"{a} vs {b}", "delta": d, "ci_low": lo,
                                    "ci_high": hi, "p": p})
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
