"""DASS-RC §5.4o: margin của E_d có khớp với margin của classifier trên cùng ảnh sinh không (chỉ dự đoán, không train).

Với mỗi bộ dữ liệu × model: nạp classifier B0 (chỉ ảnh thật, seed 2026) đã train, dự đoán trên pool ảnh sinh đã qua NC
(bỏ trùng pixel với train và trùng trong pool) của mỗi lớp, lấy margin m_clf = ±logit (lớp 1: z, lớp 0: −z; z =
log(p / (1 − p))). So với margin E_d trong rc_cache.npz (cùng công thức). KHÔNG dùng val / test.

Báo cáo theo lớp: Spearman ρ(E_d, classifier), ρ giữa các classifier với nhau (mốc trần), tỉ lệ đồng ý gate (m ≥ 0),
và mức trùng của 25 % ảnh margin thấp nhất. Ghi CSV `rc_margin_agreement.csv` vào `<results>/rc_audit/`.

    python scripts/rc_margin_agreement.py [--datasets isic rsna pcam] [--seed 2026]
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CONFIGS = {"isic": "configs/server/isic2016_rc.yaml", "rsna": "configs/server/rsna_pneumonia_rc.yaml",
           "pcam": "configs/server/pcam_rc.yaml"}
# ResNet50 = BatchNorm cố định (bnfz), như mọi kết quả DASS-RC
MODELS = {"ResNet50": (["classifier.bn_freeze=true"], "bnfz"), "ConvNeXtTiny": ([], None), "SwinT": ([], None)}
EPS = 1e-7


def classifier_margins(ds: str, model: str, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(margin classifier, margin E_d) trên pool đã qua NC, theo lớp."""
    import tensorflow as tf

    from dass.config import Layout, load_config
    from dass.engine.trainer import predict_paths
    from dass.models.classifiers import build_model
    from dass.pipeline.context import Context
    from dass.pipeline.pool import resolve_pool
    from dass.pipeline.stages import init_tensorflow
    from dass.pipeline.stages.rc import pool_size
    from dass.selection.rc import class_margin

    overrides, tag = MODELS[model]
    cfg = load_config([CONFIGS[ds]], overrides, tag)
    init_tensorflow(cfg)
    ctx = Context.create(cfg, "rc-margin-agreement")
    layout = Layout(cfg)
    cache = np.load(layout.rc_cache_npz, allow_pickle=True)
    sizes = pool_size(ctx, cfg.rc.pool_mult)
    tf.keras.backend.clear_session()
    net, _, preprocess = build_model(model, cfg.classifier)
    net.load_weights(str(layout.clf_dir / f"{model}__B0_imbalanced_k3__s{seed}.weights.h5"))
    m_clf, m_ed = {}, {}
    for c in cfg.data.class_names:
        idx = ctx.class_idx(c)
        keep = ~cache[f"{c}__nc_pixel"] & (cache[f"{c}__nc_dup_of"] < 0)
        names = cache[f"{c}__pool_names"][keep]
        pool = {Path(p).name: p for p in resolve_pool(ctx, c, sizes[c], cfg.generator.gen_seed + 7919 * idx, False,
                                                       label="_rc").final}
        _, p = predict_paths(net, preprocess, {c: [pool[n] for n in names]}, cfg, ctx.channels)
        p = np.clip(p, EPS, 1 - EPS)
        m_clf[c] = class_margin(np.log(p) - np.log1p(-p), idx)
        m_ed[c] = class_margin(cache[f"{c}__pool_logit"][keep], idx)
    return m_clf, m_ed


def low_overlap(a: np.ndarray, b: np.ndarray, q: float = 0.25) -> float:
    k = max(1, int(len(a) * q))
    return len(set(np.argsort(a)[:k]) & set(np.argsort(b)[:k])) / k


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="/data/honghanh/results/rc_audit/rc_margin_agreement.csv")
    args = ap.parse_args()
    rows = []
    for ds in args.datasets:
        clf, ed = {}, None
        for model in MODELS:
            clf[model], ed_m = classifier_margins(ds, model, args.seed)
            ed = ed or ed_m
        for c in ed:
            pairs = [("E_d", m, ed[c], clf[m][c]) for m in MODELS]
            pairs += [(a, b, clf[a][c], clf[b][c]) for a, b in itertools.combinations(MODELS, 2)]
            for a, b, x, y in pairs:
                rows.append({"dataset": ds, "class": c, "n": len(x), "a": a, "b": b,
                             "spearman": spearmanr(x, y).statistic,
                             "gate_agree": float(np.mean((x >= 0) == (y >= 0))),
                             "gate_pass_a": float(np.mean(x >= 0)), "gate_pass_b": float(np.mean(y >= 0)),
                             "low25_overlap": low_overlap(x, y)})
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Đã ghi {args.out}")


if __name__ == "__main__":
    main()
