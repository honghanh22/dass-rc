"""DASS-RC §5.4q: rò lớp của GAN có điều kiện — ảnh sinh lớp c có gần ảnh thật lớp kia hơn lớp mình không.

Chỉ đọc `rc_cache.npz` (đặc trưng E_d của ảnh thật train và toàn bộ pool); CPU, không dùng val / test.

    python scripts/rc_class_leakage.py [--root /data/honghanh/results] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

RUNS = {"ISIC": "ISIC2016/checkpoints_isic_rc1", "RSNA": "RSNA/checkpoints_rsna_rc1",
        "PCam": "PCam/checkpoints_pcam_rc1"}


def l2n(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def nn_dist(a: np.ndarray, b: np.ndarray, same: bool = False, chunk: int = 2048) -> np.ndarray:
    """Khoảng cách 1 − cos từ mỗi hàng của a tới hàng gần nhất của b (bỏ chính nó nếu same)."""
    out = np.empty(len(a))
    for s in range(0, len(a), chunk):
        sim = a[s:s + chunk] @ b.T
        if same:
            i = np.arange(s, min(s + chunk, len(a)))
            sim[i - s, i] = -np.inf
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
        classes = json.loads((data / "rc_selections" / "final.json").read_text())["meta"]["classes"]
        cache = np.load(data / "rc_cache.npz", allow_pickle=False)
        real = {c: l2n(cache[f"{c}__real_feat"]) for c in classes}
        pool = {c: l2n(cache[f"{c}__pool_feat"]) for c in classes}
        minority = min(classes, key=lambda c: len(real[c]))
        for c in classes:
            o = next(x for x in classes if x != c)
            for kind, x in (("real", real[c]), ("synthetic", pool[c])):
                d_same = nn_dist(x, real[c], same=(kind == "real"))
                d_other = nn_dist(x, real[o])
                row = {"dataset": ds, "class": c, "role": "minority" if c == minority else "majority", "kind": kind,
                       "n": len(x), "leak_rate": float((d_other < d_same).mean()),
                       "median_ratio": float(np.median(d_same / np.maximum(d_other, 1e-12)))}
                rows.append(row)
                print(f"{ds:4} {c:9} {row['role']:8} {kind:9} n={row['n']:6} leak={row['leak_rate']:.3f} "
                      f"median d_same/d_other={row['median_ratio']:.3f}", flush=True)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
