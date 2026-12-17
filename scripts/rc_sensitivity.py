"""Sensitivity analyses of the DASS-RC comparisons (docs/METHOD_RC.md §5.4t), CPU only, from saved predictions.

(a) PCam: paired bootstrap resampling whole slides (WSI clusters) instead of images.
(b) ISIC: drop test images that are pixel-identical to a train/val image, then recompute AP / ROC-AUC per seed and the
    image-level paired bootstrap.
Same seed ensembles and Holm families as scripts/paper_tables.py. Outputs (written to --out):
  sensitivity_pcam_wsi_bootstrap.csv, sensitivity_isic_dedup_bootstrap.csv, sensitivity_isic_dedup_per_seed.csv,
  sensitivity_isic_dropped.csv

    python scripts/rc_sensitivity.py --out results/<snapshot>/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_tables import FAMILIES, MODELS, RUNS, SEEDS  # noqa: E402

from dass.evaluation.statistics import holm_adjust, paired_bootstrap_auc, paired_cluster_bootstrap  # noqa: E402


def load_seeds(root: Path, ds: str, model: str, method: str) -> list[dict]:
    out = []
    for s in SEEDS:
        f = root / f"{RUNS[ds]}{MODELS[model]}" / "predictions" / f"{model}__{method}_k3__s{s}.npz"
        with np.load(f, allow_pickle=True) as d:
            out.append({"seed": s, "y": d["y_test"], "p": d["p_test"], "files": np.array([str(x) for x in d["test_files"]])})
    for d in out[1:]:
        if not np.array_equal(d["files"], out[0]["files"]):
            raise RuntimeError(f"{ds}/{model}/{method}: test file order differs between seeds")
    return out


def families_rows(ds, model, ens, boot) -> list[dict]:
    rows = []
    for metric in ("pr_auc", "roc_auc"):
        for family, pairs in FAMILIES.items():
            fam = []
            for a, b in pairs:
                (ya, fa, pa), (yb, fb, pb) = ens[a], ens[b]
                if not (np.array_equal(fa, fb) and np.array_equal(ya, yb)):
                    raise RuntimeError(f"{ds}/{model}: test files differ between {a} and {b}")
                r = boot(ya, pa, pb, metric)
                fam.append({"dataset": ds, "model": model, "metric": "ap" if metric == "pr_auc" else metric,
                            "family": family, "comparison": f"{a} vs {b}", "delta": r[0], "ci_low": r[1],
                            "ci_high": r[2], "p": r[3], **({"skipped": r[4]} if len(r) > 4 else {})})
            for r, ph in zip(fam, holm_adjust([r["p"] for r in fam])):
                r["p_holm"] = ph
            rows += fam
    return rows


def methods() -> list[str]:
    return sorted({m for pairs in FAMILIES.values() for ab in pairs for m in ab})


def pcam_wsi(root: Path, h5: Path, n_boot: int, seed: int) -> pd.DataFrame:
    import h5py
    with h5py.File(h5, "r") as f:
        g = f["test"]
        wsi_of = {f"{s}_{int(i):06d}.png": w for s, i, w in
                  zip(g["src_split"][:].astype(str), g["src_index"][:], g["wsi"][:].astype(str))}
    rows = []
    for model in MODELS:
        ens = {}
        for m in methods():
            sd = load_seeds(root, "PCam", model, m)
            ens[m] = (sd[0]["y"], sd[0]["files"], np.mean([d["p"] for d in sd], axis=0))
        files = next(iter(ens.values()))[1]
        wsi = np.array([wsi_of[Path(x).name] for x in files])
        print(f"PCam {model}: {len(files)} test patches, {len(np.unique(wsi))} WSI", flush=True)
        rows += families_rows("PCam", model, ens,
                              lambda y, a, b, met, w=wsi: paired_cluster_bootstrap(y, a, b, w, n_boot, seed, met))
    return pd.DataFrame(rows)


def img_hash(path: Path) -> str:
    return hashlib.sha1(np.asarray(Image.open(path)).tobytes()).hexdigest()


def isic_dedup(root: Path, pp: Path, split_json: Path, n_boot: int, seed: int):
    split = json.loads(split_json.read_text())
    seen = {}
    for c, parts in split.items():
        for part in ("train", "val"):
            for f in parts[part]:
                seen.setdefault(img_hash(pp / "train" / c / f), []).append(f"{part}/{c}/{f}")
    files = load_seeds(root, "ISIC", "ConvNeXtTiny", "B0_imbalanced")[0]["files"]
    dropped = []
    for x in files:
        h = img_hash(pp / "test" / x)
        if h in seen:
            dropped.append({"test_file": x, "duplicate_of": ";".join(seen[h])})
    drop = {d["test_file"] for d in dropped}
    keep = np.array([x not in drop for x in files])
    print(f"ISIC: dropping {len(drop)} / {len(files)} test images", flush=True)
    per_seed, rows = [], []
    for model in MODELS:
        ens = {}
        for m in methods():
            sd = load_seeds(root, "ISIC", model, m)
            for d in sd:
                y, p = d["y"][keep], d["p"][keep]
                per_seed.append({"dataset": "ISIC", "model": model, "method": m, "seed": d["seed"],
                                 "ap_full": average_precision_score(d["y"], d["p"]),
                                 "ap_dedup": average_precision_score(y, p),
                                 "roc_auc_full": roc_auc_score(d["y"], d["p"]), "roc_auc_dedup": roc_auc_score(y, p)})
            ens[m] = (sd[0]["y"][keep], sd[0]["files"][keep], np.mean([d["p"] for d in sd], axis=0)[keep])
        rows += families_rows("ISIC", model, ens,
                              lambda y, a, b, met: paired_bootstrap_auc(y, a, b, n_boot, seed, met))
    return pd.DataFrame(dropped), pd.DataFrame(per_seed), pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/honghanh/results"))
    ap.add_argument("--pcam-h5", type=Path, default=Path("/data/honghanh/datasets/PCam/pcam_imb6.h5"))
    ap.add_argument("--isic-pp", type=Path, default=Path("/data/honghanh/local_data/isic2016/pp256_png"))
    ap.add_argument("--isic-split", type=Path,
                    default=Path("/data/honghanh/results/ISIC2016/checkpoints_isic_rc1/data/real_val_split.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=2026)
    ap.add_argument("--only", choices=("pcam", "isic"), default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "isic"):
        dropped, per_seed, boot = isic_dedup(args.root, args.isic_pp, args.isic_split, args.n_boot, args.boot_seed)
        dropped.to_csv(args.out / "sensitivity_isic_dropped.csv", index=False)
        per_seed.to_csv(args.out / "sensitivity_isic_dedup_per_seed.csv", index=False)
        boot.to_csv(args.out / "sensitivity_isic_dedup_bootstrap.csv", index=False)
    if args.only in (None, "pcam"):
        pcam_wsi(args.root, args.pcam_h5, args.n_boot, args.boot_seed).to_csv(
            args.out / "sensitivity_pcam_wsi_bootstrap.csv", index=False)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
