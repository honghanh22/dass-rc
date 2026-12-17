"""Paired bootstrap of Sens@Spec90 / Sens@Spec95 on seed ensembles (docs/METHOD_RC.md §5.4m, recomputed per §5.4u).

Comparisons A6 vs B0, B2, A0, A00, BF_focal, BL_logit_adj; Holm within each dataset × model (12 tests). Image-level
class-stratified bootstrap for every dataset, plus a WSI-cluster bootstrap for PCam. CPU only.

    python scripts/rc_recall_bootstrap.py --out results/<snapshot>/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_tables import MODELS, RUNS  # noqa: E402
from rc_sensitivity import load_seeds  # noqa: E402

from dass.evaluation.statistics import holm_adjust, paired_bootstrap_auc, paired_cluster_bootstrap  # noqa: E402

A6 = "A6_dass_rc"
OTHERS = ("B0_imbalanced", "B2_ros", "A0_random", "A00_random_raw", "BF_focal", "BL_logit_adj")
METRICS = ("sens_at_spec90", "sens_at_spec95")


def pcam_wsi(files: np.ndarray, h5: Path) -> np.ndarray:
    import h5py
    with h5py.File(h5, "r") as f:
        g = f["test"]
        wsi_of = {f"{s}_{int(i):06d}.png": w for s, i, w in
                  zip(g["src_split"][:].astype(str), g["src_index"][:], g["wsi"][:].astype(str))}
    return np.array([wsi_of[Path(x).name] for x in files])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"))
    ap.add_argument("--pcam-h5", type=Path, default=Path("/data/honghanh/datasets/PCam/pcam_imb6.h5"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=2026)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in RUNS:
        for model in MODELS:
            ens = {}
            for m in (A6, *OTHERS):
                sd = load_seeds(args.root, ds, model, m)
                ens[m] = (sd[0]["y"], sd[0]["files"], np.mean([d["p"] for d in sd], axis=0))
            y, files, pa = ens[A6]
            modes = {"image": None}
            if ds == "PCam":
                modes["wsi"] = pcam_wsi(files, args.pcam_h5)
            for mode, clusters in modes.items():
                fam = []
                for metric in METRICS:
                    for b in OTHERS:
                        yb, fb, pb = ens[b]
                        if not (np.array_equal(files, fb) and np.array_equal(y, yb)):
                            raise RuntimeError(f"{ds}/{model}: test files differ between {A6} and {b}")
                        r = (paired_bootstrap_auc(y, pa, pb, args.n_boot, args.boot_seed, metric) if clusters is None
                             else paired_cluster_bootstrap(y, pa, pb, clusters, args.n_boot, args.boot_seed, metric))
                        fam.append({"dataset": ds, "model": model, "bootstrap": mode, "metric": metric,
                                    "comparison": f"{A6} vs {b}", "delta": r[0], "ci_low": r[1], "ci_high": r[2],
                                    "p": r[3]})
                for r, ph in zip(fam, holm_adjust([r["p"] for r in fam])):
                    r["p_holm"] = ph
                rows += fam
                print(f"{ds} {model} {mode}: done", flush=True)
    pd.DataFrame(rows).to_csv(args.out / "recall_bootstrap.csv", index=False)
    print(f"written: {args.out}/recall_bootstrap.csv")


if __name__ == "__main__":
    main()
