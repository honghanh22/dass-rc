"""METHOD_RC §5.4r: tư thế chụp AP / PA ở RSNA cho lần chạy DASS-RC — chỉ ĐO, CPU, không train.

(a) AUC / AP trong nhóm AP và PA; (b) mốc chỉ dùng tư thế; (c) top-K (K = số ảnh dương test): tỉ lệ ảnh âm và ảnh
âm-AP; (d) probe logistic trên đặc trưng E_d của ảnh thật train dự đoán AP, áp lên ảnh sinh A0 / A6 chọn.

    python scripts/rc_view_subgroup.py
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/data/honghanh/results/RSNA")
ZIP = Path("/data/honghanh/datasets/RSNA/pneumonia-challenge-dataset-adjudicated-kaggle_2018.zip")
OUT = Path("/data/honghanh/results/rc_audit")
VIEW_CSV = OUT / "rsna_view_position.csv"
RUNS = {"ResNet50": "results_rsna_rc1_bnfz", "ConvNeXtTiny": "results_rsna_rc1", "SwinT": "results_rsna_rc1"}
BASE = ["B0", "BF", "BL"]


def view_table() -> dict[str, str]:
    """{StudyInstanceUID: AP | PA} từ header DICOM (khoá = thư mục đầu trong zip = tên PNG)."""
    if VIEW_CSV.exists():
        df = pd.read_csv(VIEW_CSV, dtype=str)
    else:
        rows = []
        with zipfile.ZipFile(ZIP) as zf:
            for name in zf.namelist():
                if not name.endswith(".dcm"):
                    continue
                with zf.open(name) as f:
                    ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["ViewPosition"])
                rows.append({"study": name.split("/")[1], "view": str(getattr(ds, "ViewPosition", "")).strip()})
        df = pd.DataFrame(rows).drop_duplicates("study")
        df.to_csv(VIEW_CSV, index=False)
    return dict(zip(df.study, df.view))


def key(f: str) -> str:
    return Path(str(f)).name.removesuffix(".png")


def main() -> None:
    view = view_table()
    rows = []
    for model, run in RUNS.items():
        for f in sorted((ROOT / run / "predictions").glob(f"{model}__*_k3__s*.npz")):
            d = np.load(f, allow_pickle=True)
            y, p = d["y_test"].astype(int), d["p_test"].astype(float)
            v = np.array([view.get(key(t), "") for t in d["test_files"]])
            arm = str(d["method"]).split("_")[0]
            r = {"model": model, "arm": arm, "seed": int(d["seed"]), "n_missing_view": int((v == "").sum()),
                 "auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
                 "view_only_auc": roc_auc_score(y, (v == "AP").astype(float))}
            for g in ("AP", "PA"):
                m = v == g
                r[f"auc_{g}"] = roc_auc_score(y[m], p[m]) if len(set(y[m])) == 2 else np.nan
                r[f"ap_{g}"] = average_precision_score(y[m], p[m]) if len(set(y[m])) == 2 else np.nan
                r[f"prev_{g}"] = y[m].mean()
            top = np.argsort(-p, kind="stable")[: int(y.sum())]
            r["topk_neg"] = float((y[top] == 0).mean())
            r["topk_neg_AP"] = float(((y[top] == 0) & (v[top] == "AP")).mean())
            r["topk_AP"] = float((v[top] == "AP").mean())
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rsna_view_subgroup_per_seed.csv", index=False)
    cols = ["auc", "ap", "auc_AP", "ap_AP", "auc_PA", "ap_PA", "topk_neg", "topk_neg_AP", "topk_AP"]
    order = ["B0", "BF", "B2", "BL", "A00", "A0", "A1", "A2", "A3", "A4", "A6"]
    s = df.groupby(["model", "arm"])[cols].mean()
    print(f"missing view: {df.n_missing_view.max()} | view-only AUC: {df.view_only_auc.mean():.3f} | "
          f"prev AP {df.prev_AP.mean():.3f} PA {df.prev_PA.mean():.3f}")
    for model in RUNS:
        print(f"\n## {model}\n" + s.loc[model].reindex(order).round(3).to_string())
        g = s.loc[model]
        a = g.loc[[i for i in g.index if i.startswith("A")]].mean()
        b = g.loc[[i for i in BASE if i in g.index]].mean()
        print("GAN − base:", (a - b).round(3).to_dict())

    # (d) probe "trông giống AP" trên E_d
    cache = np.load(ROOT / "checkpoints_rsna_rc1/data/rc_cache.npz")
    sel = json.load(open(ROOT / "checkpoints_rsna_rc1/data/rc_selections/final.json"))["selections"]
    names = [key(n) for n in cache["train_names"]]
    feats = np.concatenate([cache["negative__real_feat"], cache["positive__real_feat"]])
    lab = np.array([0] * len(cache["negative__real_feat"]) + [1] * len(cache["positive__real_feat"]))
    va = np.array([view.get(n, "") for n in names])
    ok = va != ""
    xa, ya = feats[ok], (va[ok] == "AP").astype(int)
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    cv = cross_val_predict(probe, xa, ya, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    print(f"\n(d) probe AP từ E_d: CV AUC {roc_auc_score(ya, cv):.3f}")
    probe.fit(xa, ya)
    prow = []
    for ci, c in enumerate(["negative", "positive"]):
        real = cv[lab[ok] == ci]
        prow.append({"class": c, "set": "real_train_cv", "true_AP": ya[lab[ok] == ci].mean(), "pred_AP": (real > .5).mean()})
        pn = {n: i for i, n in enumerate(cache[f"{c}__pool_names"])}
        for m in ("A0_random", "A6_dass_rc"):
            idx = [pn[n] for n in sel[m][c]]
            prow.append({"class": c, "set": m, "true_AP": np.nan,
                         "pred_AP": (probe.predict_proba(cache[f"{c}__pool_feat"][idx])[:, 1] > .5).mean()})
    pr = pd.DataFrame(prow)
    pr.to_csv(OUT / "rsna_view_probe.csv", index=False)
    print(pr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
