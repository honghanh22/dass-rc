"""DASS-RC §5.4p: độ dư thừa và độ phủ của tập ảnh sinh đã chọn (A0, A6) và của tập hợp lệ, trên đặc trưng E_d.

Chỉ đọc `rc_cache.npz`, `rc_nc_confirmed.json`, `rc_params.json`, `rc_selections/final.json`; CPU, không dùng val / test.

    python scripts/rc_redundancy.py [--root /data/honghanh/results] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dass.selection.rc import NCResult, RCParams, select_class

RUNS = {"ISIC": "ISIC2016/checkpoints_isic_rc1", "RSNA": "RSNA/checkpoints_rsna_rc1",
        "PCam": "PCam/checkpoints_pcam_rc1"}
METHODS = ("A0_random", "A6_dass_rc")


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def nn_dist(a: np.ndarray, b: np.ndarray, same: bool, chunk: int = 2048) -> np.ndarray:
    """Khoảng cách 1 − cos từ mỗi hàng của a tới hàng gần nhất của b (bỏ chính nó nếu same)."""
    out = np.empty(len(a))
    for s in range(0, len(a), chunk):
        sim = a[s:s + chunk] @ b.T
        if same:
            idx = np.arange(s, min(s + chunk, len(a)))
            sim[idx - s, idx] = -np.inf
        out[s:s + chunk] = 1.0 - sim.max(1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"))
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    rows = []
    for ds, rel in RUNS.items():
        data = args.root / rel / "data"
        saved = json.loads((data / "rc_selections" / "final.json").read_text())
        p = json.loads((data / "rc_params.json").read_text())
        params = RCParams(**{k: p[k] for k in ("eta", "mu_percentile", "sigma", "alpha", "delta", "lam")})
        confirmed = json.loads((data / "rc_nc_confirmed.json").read_text())
        cache = np.load(data / "rc_cache.npz", allow_pickle=False)
        for ci, c in enumerate(saved["meta"]["classes"]):
            names = [str(n) for n in cache[f"{c}__pool_names"]]
            idx = {n: i for i, n in enumerate(names)}
            nc = NCResult(tau=float(cache["tau"]), nn_dist=cache[f"{c}__nc_dist"], nn_index=cache[f"{c}__nc_index"],
                          pixel_duplicate=cache[f"{c}__nc_pixel"], suspect=cache[f"{c}__nc_suspect"],
                          pool_duplicate_of=cache[f"{c}__nc_dup_of"])
            keep = nc.keep({idx[n] for n in confirmed.get(c, [])})
            k = len(cache[f"{c}__real_logit"])
            res = select_class(pool_emb=cache[f"{c}__pool_feat"], pool_logit=cache[f"{c}__pool_logit"],
                               real_emb=cache[f"{c}__real_feat"], real_logit=cache[f"{c}__real_logit"], cls=ci,
                               nc_keep=keep, k_target=k, params=params, seed=2026, methods=("A0_random",))
            pool = l2n(cache[f"{c}__pool_feat"].astype(np.float32))
            real = l2n(cache[f"{c}__real_feat"].astype(np.float32))
            r_c = float(np.median(nn_dist(real, real, same=True)))
            sets = {"eligible": np.asarray(res.eligible)}
            for m in METHODS:
                sets[m] = np.array([idx[n] for n in saved["selections"][m][c]])
            for name, ix in sets.items():
                e = pool[ix]
                d_in = nn_dist(e, e, same=True)
                d_cov = nn_dist(real, e, same=False)
                row = {"dataset": ds, "class": c, "set": name, "n": len(ix), "r_c": r_c,
                       "redundant_frac": float((d_in < r_c).mean()), "median_nn_within": float(np.median(d_in)),
                       "real_covered_frac": float((d_cov < r_c).mean()), "mean_real_to_set": float(d_cov.mean())}
                rows.append(row)
                print(f"{ds:4} {c:9} {name:10} n={row['n']:6} r_c={r_c:.4f} "
                      f"redundant={row['redundant_frac']:.3f} medNN={row['median_nn_within']:.4f} "
                      f"covered={row['real_covered_frac']:.3f} meanReal2Set={row['mean_real_to_set']:.4f}", flush=True)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
