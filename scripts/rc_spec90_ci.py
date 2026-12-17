"""CI của chênh Recall ở Specificity 90 % (khoá trên val) giữa TMU-PC và đối chứng; gộp backbone (METHOD_RC §5.4ae).

Chỉ CPU, mô tả (không p, không Holm).

    python scripts/rc_spec90_ci.py --out results/2026-12-17_cdbdb5b/paper_tmu_pc/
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
from rc_spec_locked import boot, load, val_threshold  # noqa: E402

A3 = "A3_tmu_poolcov"
REFS = ("B2_ros", "A00_random_raw", "A0_random", "B0_imbalanced")
TARGET = 0.90


def recall_at(d: dict, iv: np.ndarray, it: np.ndarray) -> float:
    th = val_threshold(d["yv"][iv], d["pv"][iv], TARGET)
    y, p = d["y"][it], d["p"][it]
    return float((p[y == 1] >= th).mean())


def boot_valtest(sa: list[dict], sb: list[dict], n_boot: int, seed: int) -> tuple[float, float]:
    """Bootstrap đồng thời val (chọn lại ngưỡng) và test, phân tầng; Δ = TB seed recall(a) − recall(b)."""
    rng = np.random.default_rng(seed)
    yv, y = sa[0]["yv"], sa[0]["y"]
    vp, vn = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
    tp, tn = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = []
    for _ in range(n_boot):
        iv = np.r_[rng.choice(vp, len(vp)), rng.choice(vn, len(vn))]
        it = np.r_[rng.choice(tp, len(tp)), rng.choice(tn, len(tn))]
        out.append(np.mean([recall_at(a, iv, it) for a in sa]) - np.mean([recall_at(b, iv, it) for b in sb]))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def dersimonian_laird(d: np.ndarray, se: np.ndarray) -> dict:
    w = 1 / se**2
    fe = (w * d).sum() / w.sum()
    q = (w * (d - fe) ** 2).sum()
    k = len(d)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (se**2 + tau2)
    est = (wr * d).sum() / wr.sum()
    s = np.sqrt(1 / wr.sum())
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return {"delta": est, "ci_low": est - 1.96 * s, "ci_high": est + 1.96 * s, "tau2": tau2, "I2": i2,
            "n_pos_delta": int((d > 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"))
    ap.add_argument("--pcam-h5", type=Path, default=Path("/data/honghanh/datasets/PCam/pcam_imb6.h5"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-boot-val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rows = []
    for ds in RUNS:
        for model in MODELS:
            sa = load(a.root, ds, model, A3)
            y, files = sa[0]["y"], sa[0]["files"]
            pa = np.array([(d["p"] >= val_threshold(d["yv"], d["pv"], TARGET)).astype(int) for d in sa])
            n_pos = int((y == 1).sum())
            r_a = pa[:, y == 1].mean()
            for ref in REFS:
                sb = load(a.root, ds, model, ref)
                if not np.array_equal(files, sb[0]["files"]):
                    raise RuntimeError(f"{ds}/{model}: test files differ ({ref})")
                pb = np.array([(d["p"] >= val_threshold(d["yv"], d["pv"], TARGET)).astype(int) for d in sb])
                obs, lo, hi, _ = boot(y, pa, pb, a.n_boot, a.seed)
                # SE từ phân bố bootstrap (dùng cho gộp): xấp xỉ bằng độ rộng CI / 3,92
                row = {"dataset": ds, "model": model, "comparison": f"{A3} vs {ref}", "n_pos_test": n_pos,
                       "recall_a3": r_a, "delta": obs, "ci_low": lo, "ci_high": hi, "se": (hi - lo) / 3.92,
                       "binom_se_recall": float(np.sqrt(r_a * (1 - r_a) / n_pos))}
                vlo, vhi = boot_valtest(sa, sb, a.n_boot_val, a.seed)
                row.update({"ci_low_valtest": vlo, "ci_high_valtest": vhi})
                if ds == "PCam":
                    _, wl, wh, _ = boot(y, pa, pb, a.n_boot, a.seed, pcam_wsi(files, a.pcam_h5))
                    row.update({"ci_low_wsi": wl, "ci_high_wsi": wh})
                rows.append(row)
            print(f"{ds} {model}: done", flush=True)
    C = pd.DataFrame(rows)
    C.to_csv(a.out / "spec90_ci.csv", index=False)
    M = []
    for (ds, cmp), g in C.groupby(["dataset", "comparison"], sort=False):
        M.append({"dataset": ds, "comparison": cmp, **dersimonian_laird(g.delta.to_numpy(), g.se.to_numpy())})
    pd.DataFrame(M).to_csv(a.out / "spec90_meta.csv", index=False)
    print(C.round(3).to_string(index=False))
    print(pd.DataFrame(M).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
