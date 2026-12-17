"""CI mô tả ΔAP lấy A3 làm trục (METHOD_RC §5.4ab): A3 − {A0, A1, A6}; không p, không Holm."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from paper_tables import MODELS, SEEDS, load  # noqa: E402

from dass.evaluation.statistics import paired_bootstrap_auc  # noqa: E402

ROOT = Path("/data/honghanh/results")
OUT = Path(__file__).parents[1] / "results" / "2026-12-17_cdbdb5b" / "a3_axis_ci.csv"
A, OTHERS = "A3_tmu_poolcov", ("A0_random", "A1_tmu", "A6_dass_rc")


def ens(ds, model, method):
    ps = [load(ROOT, ds, model, method, s) for s in SEEDS]
    return ps[0]["y_test"], np.mean([d["p_test"] for d in ps], axis=0)


rows = []
for ds in ("ISIC", "RSNA", "PCam"):
    for model in MODELS:
        y, pa = ens(ds, model, A)
        for b in OTHERS:
            yb, pb = ens(ds, model, b)
            assert np.array_equal(y, yb)
            d, lo, hi, _ = paired_bootstrap_auc(y, pa, pb, 2000, 2026, "pr_auc")
            rows.append({"dataset": ds, "model": model, "comparison": f"{A} vs {b}", "delta": d, "ci_low": lo,
                         "ci_high": hi})
            print(rows[-1])
pd.DataFrame(rows).to_csv(OUT, index=False)
