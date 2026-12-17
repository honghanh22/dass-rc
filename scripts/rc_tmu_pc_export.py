"""Xuất bộ kết quả của bài TMU-PC (METHOD_RC §5.4ac): lọc các CSV của snapshot, bỏ biến thể không báo cáo trong bài.

Snapshot gốc giữ nguyên; output ghi vào results/<snapshot>/paper_tmu_pc/.
"""
from pathlib import Path

import pandas as pd

SNAP = Path(__file__).parents[1] / "results" / "2026-12-17_cdbdb5b"
OUT = SNAP / "paper_tmu_pc"
DROP = "A6_dass_rc"
FILES = ("summary.csv", "per_seed_metrics.csv", "a3_t05_bootstrap.csv", "a3_axis_ci.csv", "margin_bins.csv",
         "spec_locked_summary.csv")

OUT.mkdir(exist_ok=True)
for name in FILES:
    df = pd.read_csv(SNAP / name)
    mask = pd.Series(False, index=df.index)
    for col in ("method", "comparison", "set", "a", "b"):
        if col in df.columns:
            mask |= df[col].astype(str).str.contains(DROP, regex=False)
    df[~mask].to_csv(OUT / name, index=False)
    print(f"{name}: {len(df)} -> {int((~mask).sum())} dòng")
