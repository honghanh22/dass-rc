"""A3 vs baselines at the fixed 0.5 threshold (docs/METHOD_RC.md §5.4aa). CPU only.

Per seed, predict positive when p_test >= 0.5. Delta = mean over 3 seeds of metric(A3) - mean over 3 seeds of
metric(baseline), metric in {recall, F1, MCC}. Paired class-stratified image bootstrap (same indices for both methods
and all seeds); PCam also a WSI-cluster bootstrap. Holm within each dataset x model x bootstrap type (12 tests).

    python scripts/rc_a3_t05_bootstrap.py --out results/<snapshot>/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_tables import MODELS, RUNS  # noqa: E402
from rc_recall_bootstrap import pcam_wsi  # noqa: E402
from rc_spec_locked import load  # noqa: E402

from dass.evaluation.statistics import holm_adjust  # noqa: E402

A3 = "A3_tmu_poolcov"
OTHERS = ("B0_imbalanced", "B2_ros", "BF_focal", "BL_logit_adj")
METRICS = ("recall", "f1", "mcc")


def metric_rows(y: np.ndarray, pred: np.ndarray, metric: str) -> np.ndarray:
    """pred: (n_seed, n) binary; returns the metric per seed (vectorised confusion counts)."""
    pos = y == 1
    tp = (pred & pos).sum(1).astype(float)
    fp = (pred & ~pos).sum(1).astype(float)
    fn = (~pred & pos).sum(1).astype(float)
    tn = (~pred & ~pos).sum(1).astype(float)
    if metric == "recall":
        return tp / np.maximum(tp + fn, 1)
    if metric == "f1":
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)


def boot(y, pa, pb, metric, n_boot, seed, clusters=None):
    def stat(idx):
        yy = y[idx]
        if yy.min() == yy.max():
            return np.nan
        return metric_rows(yy, pa[:, idx], metric).mean() - metric_rows(yy, pb[:, idx], metric).mean()
    rng = np.random.default_rng(seed)
    if clusters is None:
        P, N = np.where(y == 1)[0], np.where(y == 0)[0]
        draws = (np.r_[rng.choice(P, len(P)), rng.choice(N, len(N))] for _ in range(n_boot))
    else:
        uniq, inv = np.unique(clusters, return_inverse=True)
        mem = [np.flatnonzero(inv == k) for k in range(len(uniq))]
        draws = (np.concatenate([mem[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n_boot))
    d = np.array([stat(i) for i in draws])
    d = d[~np.isnan(d)]
    obs = stat(np.arange(len(y)))
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return obs, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"))
    ap.add_argument("--pcam-h5", type=Path, default=Path("/data/honghanh/datasets/PCam/pcam_imb6.h5"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=2026)
    args = ap.parse_args()
    rows = []
    for ds in RUNS:
        for model in MODELS:
            runs = {m: load(args.root, ds, model, m) for m in (A3, *OTHERS)}
            y, files = runs[A3][0]["y"], runs[A3][0]["files"]
            pred = {}
            for m, rs in runs.items():
                for r in rs:
                    if not (np.array_equal(r["files"], files) and np.array_equal(r["y"], y)):
                        raise RuntimeError(f"{ds}/{model}/{m}: test files differ")
                pred[m] = np.stack([r["p"] >= 0.5 for r in rs])
            modes = {"image": None}
            if ds == "PCam":
                modes["wsi"] = pcam_wsi(files, args.pcam_h5)
            for mode, clusters in modes.items():
                fam = []
                for metric in METRICS:
                    for b in OTHERS:
                        r = boot(y, pred[A3], pred[b], metric, args.n_boot, args.boot_seed, clusters)
                        fam.append({"dataset": ds, "model": model, "bootstrap": mode, "metric": metric,
                                    "comparison": f"{A3} vs {b}", "delta": r[0], "ci_low": r[1], "ci_high": r[2],
                                    "p": r[3]})
                for r, ph in zip(fam, holm_adjust([r["p"] for r in fam])):
                    r["p_holm"] = ph
                rows += fam
                print(f"{ds} {model} {mode}: done", flush=True)
    pd.DataFrame(rows).to_csv(args.out / "a3_t05_bootstrap.csv", index=False)
    print(f"written: {args.out}/a3_t05_bootstrap.csv")


if __name__ == "__main__":
    main()
