"""Recall at a validation-locked specificity target (docs/METHOD_RC.md §5.4w). CPU only.

Per run, threshold t = lowest value of p_val with val specificity >= target (predict positive when p >= t), applied
once to test. Descriptive summary for all methods; paired bootstrap of the seed-mean recall difference for A6 vs
B0, B2, A0, A00, BF_focal, BL_logit_adj with Holm within each dataset x model; WSI-cluster bootstrap for PCam.

    python scripts/rc_spec_locked.py --out results/<snapshot>/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_tables import MODELS, RUNS, SEEDS  # noqa: E402
from rc_recall_bootstrap import pcam_wsi  # noqa: E402

from dass.evaluation.statistics import holm_adjust  # noqa: E402

A6 = "A6_dass_rc"
OTHERS = ("B0_imbalanced", "B2_ros", "A0_random", "A00_random_raw", "BF_focal", "BL_logit_adj")
METHODS = ("B0_imbalanced", "B2_ros", "BF_focal", "BL_logit_adj", "A00_random_raw", "A0_random", "A1_tmu", "A2_rdc",
           "A3_tmu_poolcov", "A4_maxmargin_rdc", A6)
TARGETS = (0.90, 0.95)


def val_threshold(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Lowest candidate threshold with val specificity >= target (count-based, no float edge loss)."""
    neg = np.sort(p[y == 0])
    allowed_fp = int(np.floor((1.0 - target) * len(neg) + 1e-9))
    cands = np.unique(np.r_[p, np.inf])
    fp = len(neg) - np.searchsorted(neg, cands, side="left")  # negatives with p >= t
    return float(cands[fp <= allowed_fp].min())


def load(root: Path, ds: str, model: str, method: str) -> list[dict]:
    out = []
    for s in SEEDS:
        f = root / f"{RUNS[ds]}{MODELS[model]}" / "predictions" / f"{model}__{method}_k3__s{s}.npz"
        with np.load(f, allow_pickle=True) as d:
            out.append({"seed": s, "yv": d["y_val"].astype(int), "pv": d["p_val"], "y": d["y_test"].astype(int),
                        "p": d["p_test"], "files": np.array([str(x) for x in d["test_files"]])})
    return out


def boot(y, pred_a, pred_b, n_boot, seed, clusters=None):
    """pred_*: (n_seed, n) binary. Δ = mean over seeds of recall(a) − recall(b)."""
    def stat(idx):
        yy = y[idx]
        pos = yy == 1
        if not pos.any():
            return np.nan
        return pred_a[:, idx][:, pos].mean() - pred_b[:, idx][:, pos].mean()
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
    runs, brow = [], []
    for ds in RUNS:
        for model in MODELS:
            preds = {}
            for m in METHODS:
                sd = load(args.root, ds, model, m)
                for t in TARGETS:
                    P = []
                    for d in sd:
                        th = val_threshold(d["yv"], d["pv"], t)
                        yhat = (d["p"] >= th).astype(int)
                        P.append(yhat)
                        y = d["y"]
                        runs.append({"dataset": ds, "model": model, "method": m, "seed": d["seed"], "target": t,
                                     "threshold": th, "val_spec": float(((d["pv"] < th) & (d["yv"] == 0)).sum()
                                                                        / (d["yv"] == 0).sum()),
                                     "recall": float(yhat[y == 1].mean()), "spec": float(1 - yhat[y == 0].mean())})
                    preds[(m, t)] = (sd[0]["y"], sd[0]["files"], np.array(P))
            y, files, _ = preds[(A6, TARGETS[0])]
            modes = {"image": None}
            if ds == "PCam":
                modes["wsi"] = pcam_wsi(files, args.pcam_h5)
            for mode, cl in modes.items():
                fam = []
                for t in TARGETS:
                    for b in OTHERS:
                        yb, fb, pb = preds[(b, t)]
                        if not (np.array_equal(files, fb) and np.array_equal(y, yb)):
                            raise RuntimeError(f"{ds}/{model}: test files differ ({b})")
                        r = boot(y, preds[(A6, t)][2], pb, args.n_boot, args.boot_seed, cl)
                        fam.append({"dataset": ds, "model": model, "bootstrap": mode, "target": t,
                                    "comparison": f"{A6} vs {b}", "delta": r[0], "ci_low": r[1], "ci_high": r[2],
                                    "p": r[3]})
                for r, ph in zip(fam, holm_adjust([r["p"] for r in fam])):
                    r["p_holm"] = ph
                brow += fam
            print(f"{ds} {model}: done", flush=True)
    R = pd.DataFrame(runs)
    R.to_csv(args.out / "spec_locked_runs.csv", index=False)
    S = (R.groupby(["dataset", "target", "model", "method"])[["recall", "spec", "val_spec"]].mean()
         .groupby(["dataset", "target", "method"]).mean().reset_index())
    S.to_csv(args.out / "spec_locked_summary.csv", index=False)
    pd.DataFrame(brow).to_csv(args.out / "spec_locked_bootstrap.csv", index=False)
    print(f"written: {args.out}/spec_locked_*.csv")


if __name__ == "__main__":
    main()
