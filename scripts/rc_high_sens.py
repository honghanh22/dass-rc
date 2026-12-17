# ruff: noqa: E702, B023
"""Metric ưu tiên không bỏ sót bệnh: ngưỡng chọn trên val cho độ nhạy ≥ mục tiêu (METHOD_RC §5.4af). Chỉ CPU, mô tả.

    python scripts/rc_high_sens.py --out results/2026-12-17_cdbdb5b/paper_tmu_pc/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_tables import MODELS, RUNS  # noqa: E402
from rc_spec_locked import load  # noqa: E402

METHODS = ("B0_imbalanced", "B2_ros", "BF_focal", "BL_logit_adj", "A00_random_raw", "A0_random", "A1_tmu", "A2_rdc",
           "A3_tmu_poolcov", "A4_maxmargin_rdc")
A3 = "A3_tmu_poolcov"
REFS = ("A0_random", "B0_imbalanced", "B2_ros", "BF_focal", "BL_logit_adj")
TARGETS = (0.90, 0.95)


def sens_threshold(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Ngưỡng lớn nhất với độ nhạy (p ≥ t) ≥ target (đếm số, không lệch số thực)."""
    pos = np.sort(p[y == 1])[::-1]
    need = int(np.ceil(target * len(pos) - 1e-9))
    return float(pos[need - 1])


def spec_at_sens_test(y: np.ndarray, p: np.ndarray, target: float) -> float:
    t = sens_threshold(y, p, target)
    return float((p[y == 0] < t).mean())


def metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    tp = int(((yhat == 1) & (y == 1)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    sens = tp / (tp + fn); spec = tn / (tn + fp)
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f2 = 5 * ppv * sens / (4 * ppv + sens) if tp else 0.0
    return {"sens": sens, "spec": spec, "fn": fn, "n_pos": tp + fn, "fnr": fn / (tp + fn), "npv": npv, "ppv": ppv,
            "f2": f2}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    runs, ci = [], []
    for ds in RUNS:
        for model in MODELS:
            preds = {}
            for m in METHODS:
                sd = load(a.root, ds, model, m)
                for t in TARGETS:
                    P = []
                    for d in sd:
                        th = sens_threshold(d["yv"], d["pv"], t)
                        yhat = (d["p"] >= th).astype(int)
                        P.append(yhat)
                        runs.append({"dataset": ds, "model": model, "method": m, "seed": d["seed"], "target": t,
                                     "threshold": th, **metrics(d["y"], yhat),
                                     "spec_at_sens_test": spec_at_sens_test(d["y"], d["p"], t)})
                    preds[(m, t)] = (sd[0]["y"], sd[0]["files"], np.array(P))
            for t in TARGETS:
                y, files, pa = preds[(A3, t)]
                rng = np.random.default_rng(a.seed)
                P_, N_ = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
                idx = [np.r_[rng.choice(P_, len(P_)), rng.choice(N_, len(N_))] for _ in range(a.n_boot)]
                for ref in REFS:
                    yb, fb, pb = preds[(ref, t)]
                    if not np.array_equal(files, fb):
                        raise RuntimeError(f"{ds}/{model}: test files differ ({ref})")
                    def dspec(i):
                        neg = y[i] == 0
                        return (1 - pa[:, i][:, neg].mean()) - (1 - pb[:, i][:, neg].mean())
                    def dsens(i):
                        pos = y[i] == 1
                        return pa[:, i][:, pos].mean() - pb[:, i][:, pos].mean()
                    allidx = np.arange(len(y))
                    bs = np.array([dspec(i) for i in idx]); bn = np.array([dsens(i) for i in idx])
                    ci.append({"dataset": ds, "model": model, "target": t, "comparison": f"{A3} vs {ref}",
                               "d_spec": dspec(allidx), "d_spec_lo": np.quantile(bs, .025),
                               "d_spec_hi": np.quantile(bs, .975), "d_sens": dsens(allidx),
                               "d_sens_lo": np.quantile(bn, .025), "d_sens_hi": np.quantile(bn, .975)})
            print(f"{ds} {model}: done", flush=True)
    R = pd.DataFrame(runs)
    R.to_csv(a.out / "high_sens_runs.csv", index=False)
    cols = ["sens", "spec", "fn", "n_pos", "fnr", "npv", "ppv", "f2", "spec_at_sens_test"]
    S = R.groupby(["dataset", "target", "model", "method"])[cols].mean().groupby(["dataset", "target", "method"]).mean()
    S.reset_index().to_csv(a.out / "high_sens_summary.csv", index=False)
    pd.DataFrame(ci).to_csv(a.out / "high_sens_ci.csv", index=False)
    print("written")


if __name__ == "__main__":
    main()
