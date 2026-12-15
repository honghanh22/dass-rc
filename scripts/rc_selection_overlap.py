"""DASS-RC: mức trùng giữa các tập ảnh sinh đã chọn (đọc `rc_selections/final.json`, không cần GPU).

Với mỗi bộ dữ liệu và lớp: tỉ lệ trùng |X ∩ Y| / K (K = số ảnh chọn mỗi lớp) và Jaccard |X ∩ Y| / |X ∪ Y| giữa các
cách chọn A0–A6. Kết quả 14/12/2026: A6 ∩ A0 trùng 0,43–0,68 (≈ mức hai lần chọn ngẫu nhiên độc lập = tỉ lệ chọn),
A6 ∩ A1 trùng 0,92–0,98 (RDC chỉ đổi 2–8 % lựa chọn của TMU).

    python scripts/rc_selection_overlap.py [--root /data/honghanh/results] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RUNS = {"ISIC": "ISIC2016/checkpoints_isic_rc1", "RSNA": "RSNA/checkpoints_rsna_rc1",
        "PCam": "PCam/checkpoints_pcam_rc1"}
METHODS = ["A0_random", "A1_tmu", "A2_rdc", "A3_tmu_poolcov", "A4_maxmargin_rdc", "A6_dass_rc"]


def overlaps(selections: dict[str, dict[str, list[str]]]) -> list[dict]:
    rows = []
    for c in selections[METHODS[0]]:
        for i, a in enumerate(METHODS):
            for b in METHODS[i + 1:]:
                x, y = set(selections[a][c]), set(selections[b][c])
                inter = len(x & y)
                rows.append({"class": c, "a": a, "b": b, "k": len(x), "overlap": inter / len(x),
                             "jaccard": inter / len(x | y)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="/data/honghanh/results")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    out = []
    for ds, run in RUNS.items():
        path = Path(args.root) / run / "data" / "rc_selections" / "final.json"
        if not path.exists():
            print(f"[bỏ qua] {ds}: không có {path}")
            continue
        for r in overlaps(json.loads(path.read_text())["selections"]):
            out.append({"dataset": ds, **r})
    for r in out:
        if "A6_dass_rc" in (r["a"], r["b"]) or r["b"] == "A0_random" or r["a"] == "A0_random":
            print(f"{r['dataset']:5s} {r['class']:10s} {r['a']:17s} ∩ {r['b']:17s} K={r['k']:6d} "
                  f"trùng {r['overlap']:.3f}  Jaccard {r['jaccard']:.3f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
