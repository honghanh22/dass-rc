"""AUM trên đặc trưng đóng băng (METHOD_RC §5.4e-4): ConvNeXt-T ImageNet KHÔNG fine-tune -> đặc trưng 768 chiều ->
head tuyến tính SGD (numpy). Cấu hình CHÍNH = cách dựng AUM-bin (đổi nhãn 1/3 ảnh thật mỗi lớp, τ theo lớp, phân vị
99 %, sampler lớp × nguồn); phụ = AUM chuẩn (lớp giả N/3, lấy mẫu đều, α chung). Chỉ train, không val / test.

    dass-python scripts/aum_frozen_features.py -c configs/server/isic2016_rc.yaml
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from dass.config import load_config
from dass.pipeline.context import Context
from dass.pipeline.stages import init_tensorflow
from dass.pipeline.stages.rc import _aum_items
from dass.selection.aum import (
    aum,
    binary_aum,
    class_thresholds,
    flip,
    flip_sets,
    heldout_recall,
    keep_mask,
    linear_logit_history,
    threshold,
    threshold_sets,
    with_fake_class,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ctx = Context.create(cfg, "rc-aum-frozen")
    init_tensorflow(cfg)
    layout, rc = ctx.layout, cfg.rc
    it = _aum_items(cfg, ctx)
    paths, labels, real, n = it["paths"], it["labels"], it["real"], it["n"]

    feat_file = layout.data_dir / "rc_aum_frozen_feats.npz"
    if feat_file.exists():
        with np.load(feat_file) as z:
            if [str(p) for p in z["paths"]] != list(paths):
                raise RuntimeError(f"{feat_file}: danh sách ảnh khác -> xoá / chuyển file rồi chạy lại")
            f = z["feat"]
    else:
        from dass.data.loaders import paths_dataset
        from dass.models.classifiers import build_model

        _, base, preprocess = build_model(rc.search_model, cfg.classifier)      # trọng số ImageNet, không train
        ds = paths_dataset(paths, cfg.classifier.size, ctx.channels, preprocess, 64)
        f = base.predict(ds, verbose=0).astype(np.float32)
        np.savez(feat_file, feat=f, paths=np.array(paths))
    x = (f - f.mean(0)) / (f.std(0) + 1e-6)
    print(f"Đặc trưng {x.shape}; {int(real.sum())} ảnh thật + {int((~real).sum())} ảnh sinh", flush=True)

    # ---- CHÍNH: cách dựng AUM-bin
    idx = flip_sets(labels, real, rc.aum_bin_frac, seed=cfg.seed)
    lab = flip(labels, idx)
    is_thr = np.zeros(n, bool)
    is_thr[idx] = True
    groups = [np.flatnonzero((lab == y) & (real if s else ~real)) for y in (0, 1) for s in (True, False)]
    h = linear_logit_history(x, lab, 1, epochs=30, lr=0.1, momentum=0.9, weight_decay=1e-4, batch=64,
                             seed=rc.search_seed, groups=groups)
    a = binary_aum(h, lab)
    tau = class_thresholds(a, lab, idx, rc.aum_bin_quantile)
    keep = keep_mask(a, lab, tau)
    rec = heldout_recall(a, lab, idx, rc.aum_bin_quantile, seed=cfg.seed)
    clean = real & ~is_thr
    names = cfg.data.class_names
    clean_flag = {c: float(1 - keep[clean & (labels == ctx.class_idx(c))].mean()) for c in names}
    auc = {c: float(roc_auc_score((~is_thr[real & (lab == ctx.class_idx(c))]).astype(int),
                                  a[real & (lab == ctx.class_idx(c))])) for c in names}
    syn_keep = {c: [int(keep[~real & (labels == ctx.class_idx(c))].sum()),
                    int((~real & (labels == ctx.class_idx(c))).sum())] for c in names}
    ok = rec >= 0.8 and all(v <= 0.2 for v in clean_flag.values())
    main_res = {"tau": tau, "heldout_flip_rejected": rec, "clean_real_flagged": clean_flag, "auc_flip_vs_clean": auc,
                "synthetic_kept": syn_keep, "criteria_met": bool(ok)}

    # ---- PHỤ: AUM chuẩn (lớp giả)
    thr = threshold_sets(n, 2, seed=cfg.seed, runs=1)[0]
    lab3 = with_fake_class(labels, thr, 2)
    h3 = linear_logit_history(x, lab3, 3, epochs=30, lr=0.1, momentum=0.9, weight_decay=1e-4, batch=64,
                              seed=rc.search_seed)
    a3 = aum(h3, lab3)
    alpha = threshold(a3, thr)
    scored = np.setdiff1d(np.arange(n), thr)
    std_res = {"alpha": alpha, "flagged_rate": float(np.mean(a3[scored] <= alpha)),
               "real_flagged": {c: float(np.mean(a3[scored][(real[scored]) & (labels[scored] == ctx.class_idx(c))]
                                                 <= alpha)) for c in names}}
    res = {"main_aum_bin": main_res, "secondary_standard": std_res,
           "head": "linear, SGD lr 0.1 m 0.9 wd 1e-4 b64, 30 epoch", "features": f"{rc.search_model} ImageNet frozen"}
    out = layout.data_dir / "rc_aum_frozen.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print("Tiêu chí (≥ 80 % / ≤ 20 %):", "ĐẠT" if ok else "KHÔNG ĐẠT")


if __name__ == "__main__":
    main()
