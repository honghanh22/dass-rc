"""Margin distribution of the selected synthetic sets vs. real training images (docs/METHOD_RC.md §5.4v). CPU only.

Per dataset and class: 5 bins at the quintiles of the real-image E_d margin; share of real, raw pool, eligible ℰ_c
(after NC + gate) and each selection method per bin; total-variation distance to the real distribution; feasibility of a
margin-matched selection (quota per bin = round(K_c · real share) vs. eligible candidates in the bin).

    python scripts/rc_margin_bins.py --out results/<snapshot>/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dass.selection.rc import class_margin

DATA = {"ISIC": "ISIC2016/checkpoints_isic_rc1", "RSNA": "RSNA/checkpoints_rsna_rc1", "PCam": "PCam/checkpoints_pcam_rc1"}
SETS = ("A00_random_raw", "A0_random", "A1_tmu", "A3_tmu_poolcov", "A4_maxmargin_rdc", "A6_dass_rc")


def binof(m: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, m, side="right")          # 0 = bin thấp nhất


def share(m: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.bincount(binof(m, edges), minlength=5) / max(len(m), 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, summ = [], []
    for ds, rel in DATA.items():
        d = args.root / rel / "data"
        cache = np.load(d / "rc_cache.npz")
        final = json.loads((d / "rc_selections" / "final.json").read_text())
        confirmed = json.loads((d / "rc_nc_confirmed.json").read_text())
        classes = list(final["meta"]["classes"])
        for ci, c in enumerate(classes):
            m_real = class_margin(cache[f"{c}__real_logit"], ci)
            m_pool = class_margin(cache[f"{c}__pool_logit"], ci)
            names = np.array([str(x) for x in cache[f"{c}__pool_names"]])
            after_nc = ~cache[f"{c}__nc_pixel"] & (cache[f"{c}__nc_dup_of"] < 0) & ~np.isin(names, confirmed.get(c, []))
            elig = after_nc & (m_pool >= 0)
            meta = final["meta"]["classes"][c]
            if int(after_nc.sum()) != meta["after_nc"] or int(elig.sum()) != meta["eligible"]:
                raise RuntimeError(f"{ds}/{c}: NC / gate counts differ from final.json meta")
            edges = np.quantile(m_real, [0.2, 0.4, 0.6, 0.8])
            ref = share(m_real, edges)
            idx = {n: i for i, n in enumerate(names)}
            groups = {"real": m_real, "pool": m_pool, "eligible": m_pool[elig]}
            groups |= {s: m_pool[[idx[n] for n in final["selections"][s][c]]] for s in SETS}
            for g, m in groups.items():
                sh = share(m, edges)
                rows.append({"dataset": ds, "class": c, "set": g, "n": len(m),
                             **{f"bin{b + 1}": sh[b] for b in range(5)},
                             "tv_to_real": 0.5 * np.abs(sh - ref).sum(), "frac_margin_lt0": float((m < 0).mean()),
                             "median_margin": float(np.median(m))})
            K = meta["K_c"]
            quota = np.round(K * ref).astype(int)
            avail = np.bincount(binof(m_pool[elig], edges), minlength=5)
            short = np.maximum(quota - avail, 0)
            summ.append({"dataset": ds, "class": c, "K_c": K, "real_frac_margin_lt0": float((m_real < 0).mean()),
                         **{f"quota_bin{b + 1}": int(quota[b]) for b in range(5)},
                         **{f"avail_bin{b + 1}": int(avail[b]) for b in range(5)},
                         "shortfall": int(short.sum()), "shortfall_frac": float(short.sum() / K)})
    pd.DataFrame(rows).to_csv(args.out / "margin_bins.csv", index=False)
    pd.DataFrame(summ).to_csv(args.out / "margin_match_feasibility.csv", index=False)
    print(f"written: {args.out}/margin_bins.csv, margin_match_feasibility.csv")


if __name__ == "__main__":
    main()
