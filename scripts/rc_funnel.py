"""Bảng số ảnh qua từng bước lọc (pool → NC → gate → K_c) của mỗi lớp, đọc từ artefact của lần chạy (chỉ CPU).

    python scripts/rc_funnel.py --root /data/honghanh/results --out results/<snapshot>/paper_tmu_pc/funnel.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = {"ISIC": "ISIC2016/checkpoints_isic_rc1", "RSNA": "RSNA/checkpoints_rsna_rc1", "PCam": "PCam/checkpoints_pcam_rc1"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for ds, rel in RUNS.items():
        d = a.root / rel / "data"
        meta = json.loads((d / "rc_selections" / "final.json").read_text())["meta"]["classes"]
        conf = json.loads((d / "rc_nc_confirmed.json").read_text())
        z = np.load(d / "rc_cache.npz")
        for c, m in meta.items():
            rows.append({"dataset": ds, "class": c, "K_c": m["K_c"], "pool": m["pool"],
                         "pixel_dup_train": int(z[f"{c}__nc_pixel"].sum()),
                         "pool_dup": int((z[f"{c}__nc_dup_of"] >= 0).sum()),
                         "near_train_suspects": int(z[f"{c}__nc_suspect"].sum()),
                         "confirmed_copies": len(conf.get(c, [])), "after_nc": m["after_nc"],
                         "eligible": m["eligible"], "gate_pass": round(m["eligible"] / m["after_nc"], 4),
                         "shortfall": m["shortfall"], "tau_nc": float(z["tau"])})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
