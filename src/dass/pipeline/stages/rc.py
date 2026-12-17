"""Stage DASS-RC (thuyết minh 13/11/2026).

    rc-prepare  (GPU) sinh pool ⌈3·K_c⌉ cho MỌI lớp, Inception-v3 -> NC, E_d -> đặc trưng + logit -> rc_cache.npz;
                xuất ảnh nghi vấn gần trùng để người dùng xác minh (rc_nc_review/)
    rc-select   (CPU) gate + TMU + RDC + lazy greedy cho 6 cách chọn -> rc_selections/<tên>.json
    rc-search   (GPU) dò tuần tự trên VAL: η (RDC-only) -> μ (TMU-only) -> (σ, α) (DASS-RC); khoá rc_params.json
    rc-train    (GPU) train Imbalanced, ROS và 6 cách chọn (sampler lớp × nguồn) với tham số đã khoá
    rc-hard     (GPU) A7 (khai báo 09/12/2026, sau kết quả A0–A6): độ khó ảnh thật bằng B0 dự đoán chéo k-fold trên
                train -> dò ρ trên VAL (giữ η, μ, σ, α của A6) -> train A7

K_c = N_c (số ảnh thật train lớp c). Mọi cách chọn dùng chung ℰ_c và cùng ngân sách khả thi.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ...config import Config
from ...data.variants import VariantSpec, assert_clean_eval_sets, oversample_indices, prepare_variants, variant_tag
from ...selection import IMBALANCED, OVERSAMPLE
from ...selection.rc import (
    RC_AUM_METHODS,
    RC_AUMB_METHODS,
    RC_CAL_METHODS,
    RC_DASS,
    RC_DASS_HARD,
    RC_POOLCOV,
    RC_RDC,
    RC_SELECTION_METHODS,
    RC_TMU,
    NCResult,
    RCParams,
    calibrated_gate,
    nc_check,
    nc_threshold,
    select_class,
)
from ...utils import read_json, write_json_atomic
from ..context import Context
from . import init_tensorflow, save_metrics

log = logging.getLogger(__name__)

# A00 (khai báo 09/12/2026, SAU kết quả thiết kế 1): ngẫu nhiên từ TOÀN BỘ pool thô của mỗi lớp, KHÔNG lọc (không NC,
# không gate) và KHÔNG chọn -> đo tác dụng của bước lọc (A0 vs A00). Không thuộc RC_SELECTION_METHODS.
RC_RAW_RANDOM = "A00_random_raw"
# §5.4j (khai báo 13/12/2026, SAU kết quả 3 bộ dữ liệu): A0 / A6 với số bước mỗi epoch ×2 — cùng lựa chọn ảnh với
# A0 / A6 (đọc từ rc_selections/final.json), chỉ khác số bước -> mỗi ảnh thật được thấy số lần như B0 / B2.
RC_X2_METHODS = {"A0_random_x2": "A0_random", "A6_dass_rc_x2": RC_DASS}
# §5.4l (khai báo 14/12/2026, SAU kết quả 3 bộ dữ liệu): baseline mất cân bằng bằng HÀM MẤT MÁT, chỉ ảnh thật như B0
# (xáo trộn thường, không sampler): focal loss (γ = 2) và logit adjustment (τ = 1). Tham số theo bài gốc, không dò.
RC_LOSS_METHODS = {"BF_focal": "focal", "BL_logit_adj": "logit_adj"}
RC_TRAIN_METHODS = (IMBALANCED, OVERSAMPLE, *RC_SELECTION_METHODS, RC_RAW_RANDOM)


def class_budget(ctx: Context) -> dict[str, int]:
    """K_c = N_c."""
    return {c: len(v) for c, v in ctx.train_paths.items()}


def pool_size(ctx: Context, mult: float) -> dict[str, int]:
    return {c: math.ceil(mult * k) for c, k in class_budget(ctx).items()}


def _pixel_hash(img: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def _inception(paths: list[str], channels: int, chunk: int = 2000) -> tuple[np.ndarray, list[str]]:
    from ...data.image_io import load_images
    from ...models.generator.inception import inception_features

    feats, hashes = [], []
    for s in range(0, len(paths), chunk):
        imgs = load_images(paths[s:s + chunk], channels)
        hashes.extend(_pixel_hash(im) for im in imgs)
        feats.append(inception_features(imgs))
    return np.concatenate(feats), hashes


# ------------------------------------------------------------------------------------------------------- rc-prepare
def prepare(cfg: Config) -> None:
    from ...models.generator.patches import ensure_stylegan_repo
    from ..pool import resolve_pool
    from .select import load_disease_encoder

    ctx = Context.create(cfg, "rc-prepare")
    layout, rc, classes = ctx.layout, cfg.rc, cfg.data.class_names
    sizes = pool_size(ctx, rc.pool_mult)
    pools = {c: resolve_pool(ctx, c, sizes[c], cfg.generator.gen_seed + 7919 * ctx.class_idx(c), True,
                             label="_rc", data_dir=ctx.layout.rc_data_dir).final for c in classes}
    for c in classes:
        log.info("Pool DASS-RC lớp %s: %d ảnh (K_c = %d)", c, len(pools[c]), class_budget(ctx)[c])

    # ---- NC: Inception-v3, so với TOÀN BỘ train của GAN (cả hai lớp)
    ensure_stylegan_repo(layout.sg2_repo)
    train = ctx.train_paths
    train_all = [p for c in classes for p in train[c]]
    f_train, h_train = _inception(train_all, ctx.channels)
    tau, d_real = nc_threshold(f_train, rc.nc_quantile)
    log.info("τ_NC = Q_%.2f = %.4f (khoảng cách láng giềng gần nhất giữa %d ảnh thật train)", rc.nc_quantile, tau,
             len(train_all))
    nc: dict[str, NCResult] = {}
    for c in classes:
        f_pool, h_pool = _inception(pools[c], ctx.channels)
        nc[c] = nc_check(f_pool, f_train, tau, h_pool, h_train)
        r = nc[c]
        log.info("NC lớp %s: trùng pixel %d | nghi vấn %d | trùng trong pool %d", c, int(r.pixel_duplicate.sum()),
                 int(r.suspect.sum()), int((r.pool_duplicate_of >= 0).sum()))

    # ---- E_d: đặc trưng chưa chuẩn hoá + logit (ảnh thật train và pool)
    init_tensorflow(cfg)
    ed, _ = load_disease_encoder(cfg, ctx)
    arrays: dict[str, np.ndarray] = {"tau": np.array(tau), "d_real_nn": d_real}
    for c in classes:
        fr = ed.embed(train[c], normalize=False)
        fp = ed.embed(pools[c], normalize=False)
        r = nc[c]
        arrays.update({f"{c}__real_feat": fr, f"{c}__real_logit": ed.logits(fr),
                       f"{c}__pool_feat": fp, f"{c}__pool_logit": ed.logits(fp),
                       f"{c}__pool_names": np.array([Path(p).name for p in pools[c]]),
                       f"{c}__nc_dist": r.nn_dist, f"{c}__nc_index": r.nn_index,
                       f"{c}__nc_pixel": r.pixel_duplicate, f"{c}__nc_suspect": r.suspect,
                       f"{c}__nc_dup_of": r.pool_duplicate_of})
    arrays["train_names"] = np.array([f"{Path(p).parent.name}/{Path(p).name}" for p in train_all])
    np.savez(layout.rc_cache_npz, **arrays)
    log.info("Đã lưu %s", layout.rc_cache_npz)
    _write_nc_review(cfg, ctx, pools, train_all, nc)


def _write_nc_review(cfg: Config, ctx: Context, pools: dict[str, list[str]], train_all: list[str],
                     nc: dict[str, NCResult]) -> None:
    """Danh sách + hình cặp (ảnh sinh | ảnh train gần nhất) của ảnh nghi vấn để xác minh bằng mắt."""
    from PIL import Image

    out = ctx.layout.rc_nc_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c, r in nc.items():
        for i in np.flatnonzero(r.suspect | r.pixel_duplicate):
            rows.append({"class": c, "pool_image": Path(pools[c][i]).name, "nearest_train": train_all[r.nn_index[i]],
                         "distance": float(r.nn_dist[i]), "tau": r.tau,
                         "status": "pixel_duplicate (loại)" if r.pixel_duplicate[i] else "suspect (cần xác minh)"})
            if not r.pixel_duplicate[i]:
                a = Image.open(pools[c][i]).convert("RGB")
                b = Image.open(train_all[r.nn_index[i]]).convert("RGB").resize(a.size)
                pair = Image.new("RGB", (a.width * 2 + 4, a.height), "white")
                pair.paste(a, (0, 0))
                pair.paste(b, (a.width + 4, 0))
                pair.save(out / f"{c}__{Path(pools[c][i]).stem}__vs__{Path(train_all[r.nn_index[i]]).stem}.png")
    df = pd.DataFrame(rows, columns=["class", "pool_image", "nearest_train", "distance", "tau", "status"])
    df.to_csv(out / "nc_suspects.csv", index=False)
    n_suspect = int(sum(r.suspect.sum() for r in nc.values()))
    if n_suspect:
        log.warning("%d ảnh nghi vấn gần trùng -> xem %s, rồi ghi tên ảnh ĐÃ xác minh là bản sao vào %s dạng "
                    '{"<lớp>": ["<tên ảnh>", ...]} (danh sách rỗng nếu không có ảnh nào là bản sao).',
                    n_suspect, out, ctx.layout.rc_nc_confirmed)
    elif not ctx.layout.rc_nc_confirmed.exists():
        write_json_atomic(ctx.layout.rc_nc_confirmed, {c: [] for c in nc})
        log.info("Không có ảnh nghi vấn -> ghi %s rỗng", ctx.layout.rc_nc_confirmed)


# -------------------------------------------------------------------------------------------------------- rc-select
def locked_params(cfg: Config, layout) -> RCParams:
    saved = read_json(layout.rc_params_json)
    if saved:
        return RCParams(**{k: saved[k] for k in ("eta", "mu_percentile", "sigma", "alpha", "delta", "lam")})
    rc = cfg.rc
    return RCParams(eta=rc.eta, mu_percentile=rc.mu_percentile, sigma=rc.sigma, alpha=rc.alpha, delta=rc.delta,
                    lam=rc.lam)


def params_tag(p: RCParams) -> str:
    return f"eta{p.eta:g}_mu{p.mu_percentile:g}_sig{p.sigma:g}_a{p.alpha:g}"


def selection_fingerprint(layout, params: RCParams, methods: tuple[str, ...], k: dict[str, int], seed: int,
                          confirmed: dict, rename: dict[str, str] | None) -> str:
    """sha1 của mọi đầu vào quyết định kết quả chọn ảnh (cache theo kích thước + mtime, code theo nội dung)."""
    from ...selection import rc as rc_mod

    st = layout.rc_cache_npz.stat()
    key = {"params": params.__dict__, "methods": list(methods), "k": k, "seed": seed, "confirmed": confirmed,
           "rename": rename, "cache": [st.st_size, st.st_mtime_ns],
           "code": hashlib.sha1(Path(rc_mod.__file__).read_bytes()).hexdigest()}
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def select(cfg: Config, params: RCParams | None = None, methods: tuple[str, ...] = RC_SELECTION_METHODS,
           name: str = "final", ctx: Context | None = None,
           difficulty: dict[str, np.ndarray] | None = None,
           gate_override: dict[str, np.ndarray] | None = None, rename: dict[str, str] | None = None) -> Path:
    """Chọn ảnh cho mỗi lớp; ghi rc_selections/<name>.json = {"selections": {cách: {lớp: [tên]}}, "meta": …}."""
    ctx = ctx or Context.create(cfg, "rc-select")
    layout, classes = ctx.layout, cfg.data.class_names
    params = params or locked_params(cfg, layout)
    if not layout.rc_cache_npz.exists():
        raise RuntimeError(f"Chưa có {layout.rc_cache_npz} -> chạy `dass rc-prepare` trước")
    confirmed = read_json(layout.rc_nc_confirmed)
    if confirmed is None:
        raise RuntimeError(f"Chưa xác minh ảnh nghi vấn gần trùng: tạo {layout.rc_nc_confirmed} (xem rc_nc_review/)")
    k = class_budget(ctx)
    out = layout.rc_selections_dir / f"{name}.json"
    # Dùng lại lần chọn trước nếu MỌI đầu vào giống hệt (chọn ảnh là tất định): tiết kiệm ~20 phút CPU mỗi lần job
    # khởi động lại sau giới hạn 2 giờ GPU. Không áp dụng cho difficulty / gate_override (đầu vào là mảng tính lại).
    fp = None
    if difficulty is None and gate_override is None:
        fp = selection_fingerprint(layout, params, methods, k, cfg.seed, confirmed, rename)
        old = read_json(out, default=None)
        if old and old.get("meta", {}).get("fingerprint") == fp:
            log.info("Dùng lại %s (cùng tham số, cache, ngân sách, seed và code chọn ảnh)", out)
            return out
    cache = np.load(layout.rc_cache_npz, allow_pickle=False)
    sel: dict[str, dict[str, list[str]]] = {m: {} for m in methods}
    meta: dict = {"params": params.__dict__, "classes": {}}
    if fp is not None:
        meta["fingerprint"] = fp
    for c in classes:
        names = [str(n) for n in cache[f"{c}__pool_names"]]
        r = NCResult(tau=float(cache["tau"]), nn_dist=cache[f"{c}__nc_dist"], nn_index=cache[f"{c}__nc_index"],
                     pixel_duplicate=cache[f"{c}__nc_pixel"], suspect=cache[f"{c}__nc_suspect"],
                     pool_duplicate_of=cache[f"{c}__nc_dup_of"])
        idx = {n: i for i, n in enumerate(names)}
        keep = r.keep({idx[n] for n in confirmed.get(c, [])})
        sel_methods = tuple(m for m in methods if m != RC_RAW_RANDOM)
        res = select_class(pool_emb=cache[f"{c}__pool_feat"], pool_logit=cache[f"{c}__pool_logit"],
                           real_emb=cache[f"{c}__real_feat"], real_logit=cache[f"{c}__real_logit"],
                           cls=ctx.class_idx(c), nc_keep=keep, k_target=k[c], params=params, seed=cfg.seed,
                           methods=sel_methods, real_difficulty=None if difficulty is None else difficulty[c],
                           gate_override=None if gate_override is None else gate_override[c])
        for m in sel_methods:
            sel[m][c] = [names[i] for i in res.selections[m]]
        if RC_RAW_RANDOM in methods:      # cùng ngân sách K_c với các cách chọn khác, lấy từ cả pool chưa lọc
            raw = np.random.default_rng([cfg.seed, ctx.class_idx(c)]).choice(len(names), size=k[c], replace=False)
            sel[RC_RAW_RANDOM][c] = [names[i] for i in np.sort(raw)]
        meta["classes"][c] = {"K_c": k[c], "pool": len(names), "after_nc": int(keep.sum()),
                              "eligible": len(res.eligible), "budget": res.budget, "shortfall": res.shortfall,
                              "h": res.h, "mu": res.mu}
        log.info("Lớp %s: pool %d | sau NC %d | qua gate %d | ngân sách %d (thiếu %d) | h = %.4f | μ = %.3f", c,
                 len(names), int(keep.sum()), len(res.eligible), res.budget, res.shortfall, res.h, res.mu)
    if rename:
        sel = {rename.get(m, m): v for m, v in sel.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, {"selections": sel, "meta": meta})
    return out


# --------------------------------------------------------------------------------------------------------- training
def _specs(ctx: Context, selection_file: Path, methods: list[str], suffix: str = "") -> dict[str, VariantSpec]:
    from ..pool import resolve_pool

    cfg = ctx.cfg
    b = ctx.budget
    specs: dict[str, VariantSpec] = {}
    if IMBALANCED in methods:
        specs[IMBALANCED] = VariantSpec()
    for m, loss in RC_LOSS_METHODS.items():
        if m in methods:
            specs[m] = VariantSpec(loss=loss)
    if OVERSAMPLE in methods:
        real_min = ctx.train_paths[b.minority]
        n_extra = b.n_real[b.majority] - b.n_real[b.minority]
        specs[OVERSAMPLE] = VariantSpec(extra_real=[real_min[i] for i in oversample_indices(len(real_min), n_extra,
                                                                                             cfg.seed)])
    rc_methods = [m for m in methods
                  if m in RC_SELECTION_METHODS or m in (RC_DASS_HARD, RC_RAW_RANDOM, RC_POOLCOV) or m in RC_AUM_METHODS or m in RC_AUMB_METHODS
                  or m in RC_CAL_METHODS or m in RC_X2_METHODS]
    if rc_methods:
        saved = read_json(selection_file)["selections"]
        sizes = pool_size(ctx, cfg.rc.pool_mult)
        pools = {c: {Path(p).name: p for p in resolve_pool(ctx, c, sizes[c],
                                                            cfg.generator.gen_seed + 7919 * ctx.class_idx(c), False,
                                                            label="_rc", data_dir=ctx.layout.rc_data_dir).final}
                 for c in cfg.data.class_names}
        for m in rc_methods:
            specs[f"{m}{suffix}"] = VariantSpec(synth_by_class={c: [pools[c][n] for n in names]
                                                                for c, names in saved[RC_X2_METHODS.get(m, m)].items()},
                                                sampler="class_source", steps_mult=2 if m in RC_X2_METHODS else 1)
    return specs


def _train(cfg: Config, ctx: Context, model: str, seeds: list[int], specs: dict[str, VariantSpec],
           pred_dir: Path | None = None, predict_test: bool = True) -> None:
    from ...engine.trainer import run_experiments

    if not cfg.classifier.fixed_steps:
        raise ValueError("DASS-RC cần classifier.fixed_steps: true (mọi phương pháp cùng số update)")
    variants = prepare_variants(ctx.layout.variants, ctx.layout.train_pp, ctx.split, ctx.budget.minority, specs,
                                cfg.rc.pool_mult)
    params_sha1 = (hashlib.sha1(ctx.layout.rc_params_json.read_bytes()).hexdigest()
                   if ctx.layout.rc_params_json.exists() else "")
    meta = {}
    for name, spec in specs.items():
        tag = variant_tag(name, cfg.rc.pool_mult)
        meta[tag] = {"k": cfg.rc.pool_mult, "rc_params_sha1": params_sha1}
        if spec.synth_by_class:   # tập ảnh sinh đã chọn: tên file theo lớp, sắp xếp -> đổi tập chọn thì đổi hash
            canon = json.dumps({c: sorted(Path(x).name for x in v) for c, v in spec.synth_by_class.items()},
                               sort_keys=True)
            meta[tag]["selection_sha1"] = hashlib.sha1(canon.encode()).hexdigest()
    assert_clean_eval_sets(variants, ctx.layout.test_pp, cfg.data.class_names)
    run_experiments(cfg, ctx.layout, model, variants, seeds, ctx.channels, train_real=ctx.train_paths,
                    pred_dir=pred_dir, predict_test=predict_test, meta=meta)


SIGW_SUFFIX = "__sigw"


def sigw_choose(ref_ap: float, cand_aps: dict[float, float]) -> float | None:
    """§5.4x: σ ứng viên có val AP lớn nhất, chỉ khi HƠN HẲN cấu hình đã khoá; hoà -> giữ khoá (None), rồi σ nhỏ hơn."""
    best_sigma, best_ap = None, ref_ap
    for sg in sorted(cand_aps):
        if cand_aps[sg] > best_ap:
            best_sigma, best_ap = sg, cand_aps[sg]
    return best_sigma


def sigw_search(cfg: Config) -> dict:
    """§5.4x: thử σ ∈ rc.sigw_grid cho A6 (η, μ, α đã khoá) trên VAL; ghi rc_sigw.json. Không dự đoán test."""
    from ...data.variants import variant_tag
    from ...models.classifiers import resolve_model_name

    ctx = Context.create(cfg, "rc-sigw-search")
    init_tensorflow(cfg)
    layout, rc = ctx.layout, cfg.rc
    if layout.rc_sigw_json.exists():
        log.warning("Đã chọn σ cho A6w: %s -> giữ nguyên", read_json(layout.rc_sigw_json))
        return read_json(layout.rc_sigw_json)
    saved = read_json(layout.rc_params_json)
    if not saved:
        raise RuntimeError(f"Chưa khoá tham số ({layout.rc_params_json}) -> chạy `dass rc-search` trước")
    locked = locked_params(cfg, layout)
    model, seed = resolve_model_name(saved.get("search_model", rc.search_model)), int(saved.get("search_seed",
                                                                                                rc.search_seed))
    ref_tag = variant_tag(f"{RC_DASS}__alpha_{params_tag(locked)}", rc.pool_mult)
    ref_file = layout.rc_search_pred_dir / f"{model}__{ref_tag}__s{seed}.npz"
    if not ref_file.exists():
        raise RuntimeError(f"Thiếu dự đoán val của cấu hình đã khoá: {ref_file}")
    ref_ap = _val_ap(layout.rc_search_pred_dir, model, ref_tag, seed)
    cand_aps = {}
    for sg in rc.sigw_grid:
        cand = RCParams(**{**locked.__dict__, "sigma": float(sg)})
        suffix = f"__sigw_{params_tag(cand)}"
        vtag = variant_tag(f"{RC_DASS}{suffix}", rc.pool_mult)
        if not (layout.rc_search_pred_dir / f"{model}__{vtag}__s{seed}.npz").exists():
            sel = select(cfg, cand, (RC_DASS,), f"search__sigw__{params_tag(cand)}", ctx=ctx)
            _train(cfg, ctx, model, [seed], _specs(ctx, sel, [RC_DASS], suffix),
                   pred_dir=layout.rc_search_pred_dir, predict_test=False)
        cand_aps[float(sg)] = _val_ap(layout.rc_search_pred_dir, model, vtag, seed)
        log.info("[sigw] σ = %g -> val AP = %.4f (khoá σ = %g: %.4f)", sg, cand_aps[float(sg)], locked.sigma, ref_ap)
    chosen = sigw_choose(ref_ap, cand_aps)
    out = {"locked_sigma": locked.sigma, "locked_val_ap": ref_ap, "candidates": {f"{k:g}": v for k, v in cand_aps.items()},
           "chosen_sigma": chosen, "train_test": chosen is not None, "search_model": model, "search_seed": seed}
    write_json_atomic(layout.rc_sigw_json, out)
    log.info("A6w: %s", "σ khoá vẫn tốt nhất trên val -> không train test" if chosen is None
             else f"chọn σ = {chosen:g} -> chạy rc-sigw-train")
    return out


def sigw_train(cfg: Config, model: str, seeds: list[int] | None = None) -> None:
    """§5.4x: train A6w (σ đã chọn trên VAL) và dự đoán test vào predictions_sigw/ (tách khỏi bảng chính)."""
    ctx = Context.create(cfg, f"rc-sigw-train:{model}")
    init_tensorflow(cfg)
    info = read_json(ctx.layout.rc_sigw_json)
    if not info:
        raise RuntimeError(f"Chưa chọn σ ({ctx.layout.rc_sigw_json}) -> chạy `dass rc-sigw-search` trước")
    if info["chosen_sigma"] is None:
        log.warning("σ khoá vẫn tốt nhất trên val (§5.4x) -> không train A6w cho %s", cfg.data.name)
        return
    params = RCParams(**{**locked_params(cfg, ctx.layout).__dict__, "sigma": float(info["chosen_sigma"])})
    sel = select(cfg, params, (RC_DASS,), "sigw_final", ctx=ctx)
    _train(cfg, ctx, model, seeds or cfg.classifier.seeds, _specs(ctx, sel, [RC_DASS], SIGW_SUFFIX),
           pred_dir=ctx.layout.rc_sigw_pred_dir)


def train(cfg: Config, model: str, seeds: list[int] | None = None, methods: list[str] | None = None) -> None:
    ctx = Context.create(cfg, f"rc-train:{model}")
    init_tensorflow(cfg)
    if not ctx.layout.rc_params_json.exists():
        raise RuntimeError(f"Chưa khoá tham số ({ctx.layout.rc_params_json}) -> chạy `dass rc-search` trước")
    methods = list(methods or RC_TRAIN_METHODS)
    sel_file = select(cfg, methods=(*RC_SELECTION_METHODS, RC_RAW_RANDOM), name="final", ctx=ctx)
    _train(cfg, ctx, model, seeds or cfg.classifier.seeds, _specs(ctx, sel_file, methods))


def poolcov_train(cfg: Config, model: str, seeds: list[int] | None = None) -> None:
    """§5.4ad: A5 (chỉ độ phủ kho, α = 0), cùng ℰ_c, ngân sách và tham số khoá; ghi rc_selections/final_poolcov.json."""
    ctx = Context.create(cfg, f"rc-poolcov:{model}")
    init_tensorflow(cfg)
    if not ctx.layout.rc_params_json.exists():
        raise RuntimeError(f"Chưa khoá tham số ({ctx.layout.rc_params_json}) -> chạy `dass rc-search` trước")
    sel = select(cfg, methods=(RC_POOLCOV,), name="final_poolcov", ctx=ctx)
    _train(cfg, ctx, model, seeds or cfg.classifier.seeds, _specs(ctx, sel, [RC_POOLCOV]))


# -------------------------------------------------------------------------------------------------------- rc-search
def _val_ap(pred_dir: Path, model: str, tag: str, seed: int) -> float:
    from sklearn.metrics import average_precision_score

    with np.load(pred_dir / f"{model}__{tag}__s{seed}.npz", allow_pickle=True) as d:
        return float(average_precision_score(d["y_val"], d["p_val"]))


def search(cfg: Config) -> RCParams:
    """Dò tuần tự trên VAL (không dự đoán test), khoá từng giai đoạn; hoà -> giá trị đứng trước trong lưới."""
    from ...data.variants import variant_tag
    from ...models.classifiers import resolve_model_name

    ctx = Context.create(cfg, "rc-search")
    init_tensorflow(cfg)
    layout, rc = ctx.layout, cfg.rc
    if layout.rc_params_json.exists():
        log.warning("Đã khoá tham số: %s -> giữ nguyên", read_json(layout.rc_params_json))
        return locked_params(cfg, layout)
    model, seed = resolve_model_name(rc.search_model), rc.search_seed
    p = RCParams(eta=rc.eta, mu_percentile=rc.mu_percentile, sigma=rc.sigma, alpha=rc.alpha, delta=rc.delta,
                 lam=rc.lam)
    log_rows = []

    def run_phase(phase: str, method: str, candidates: list[RCParams]) -> RCParams:
        best, best_ap = None, -np.inf
        for cand in candidates:
            name = f"search__{phase}__{params_tag(cand)}"
            suffix = f"__{phase}_{params_tag(cand)}"
            vtag = variant_tag(f"{method}{suffix}", rc.pool_mult)
            if not (layout.rc_search_pred_dir / f"{model}__{vtag}__s{seed}.npz").exists():
                # chạy lại sau khi dừng: cấu hình đã có .npz thì không chọn lại (chọn ảnh PCam tốn ~10 phút)
                sel = select(cfg, cand, (method,), name, ctx=ctx)
                _train(cfg, ctx, model, [seed], _specs(ctx, sel, [method], suffix),
                       pred_dir=layout.rc_search_pred_dir, predict_test=False)
            ap = _val_ap(layout.rc_search_pred_dir, model, vtag, seed)
            log.info("[%s] %s -> val AP = %.4f", phase, params_tag(cand), ap)
            log_rows.append({"phase": phase, "method": method, **cand.__dict__, "val_ap": ap})
            if ap > best_ap:
                best, best_ap = cand, ap
        log.info("[%s] khoá %s (val AP = %.4f)", phase, params_tag(best), best_ap)
        return best

    p = run_phase("eta", RC_RDC, [RCParams(**{**p.__dict__, "eta": e}) for e in rc.eta_grid])
    # σ không đổi THỨ TỰ của TMU-only (top-K theo |m̄ − μ|) -> dò μ bằng TMU-only, dò (σ, α) bằng DASS-RC
    p = run_phase("tmu", RC_TMU, [RCParams(**{**p.__dict__, "mu_percentile": m}) for m in rc.mu_grid])
    p = run_phase("alpha", RC_DASS, [RCParams(**{**p.__dict__, "sigma": sg, "alpha": a})
                                     for sg in rc.sigma_grid for a in rc.alpha_grid])
    save_metrics(layout, "rc_search", pd.DataFrame(log_rows))
    write_json_atomic(layout.rc_params_json, {**p.__dict__, "search_model": model, "search_seed": seed,
                                              "coverage": "facility+log"})
    log.info("Đã khoá tham số DASS-RC: %s -> %s", params_tag(p), layout.rc_params_json)
    return p


# ---------------------------------------------------------------------------------------------- rc-hard (A7)
def difficulty(cfg: Config, ctx: Context) -> dict[str, np.ndarray]:
    """d(x) = −log p(đúng lớp) của B0 dự đoán CHÉO k-fold, chỉ trên ảnh thật TRAIN (val chỉ để chọn epoch của từng
    fold, không dự đoán test). Thứ tự = split[c]["train"] = thứ tự ảnh thật trong rc_cache.npz."""
    from sklearn.model_selection import StratifiedKFold

    from ...data.variants import variant_tag
    from ...engine.trainer import run_experiments
    from ...models.classifiers import resolve_model_name

    layout, rc, classes = ctx.layout, cfg.rc, cfg.data.class_names
    if layout.rc_difficulty_npz.exists():
        with np.load(layout.rc_difficulty_npz) as z:
            return {c: z[c] for c in classes}
    model, seed = resolve_model_name(rc.search_model), rc.search_seed
    items = [(c, f) for c in classes for f in ctx.split[c]["train"]]
    labels = [ctx.class_idx(c) for c, _ in items]
    folds = StratifiedKFold(rc.difficulty_folds, shuffle=True, random_state=cfg.seed)
    prob: dict[tuple[str, str], float] = {}
    for k, (_, held_idx) in enumerate(folds.split(np.zeros(len(items)), labels)):
        held = [items[i] for i in held_idx]
        held_set = set(held)
        split_k = {c: {**parts, "train": [f for f in parts["train"] if (c, f) not in held_set]}
                   for c, parts in ctx.split.items()}
        held_paths = {c: [str(layout.train_pp / c / f) for cc, f in held if cc == c] for c in classes}
        tag = f"{IMBALANCED}__cv{k}"
        variants = prepare_variants(layout.variants, layout.train_pp, split_k, ctx.budget.minority,
                                    {tag: VariantSpec()}, rc.pool_mult)
        assert_clean_eval_sets(variants, layout.test_pp, classes)
        run_experiments(cfg, layout, model, variants, [seed], ctx.channels, train_real=held_paths,
                        pred_dir=layout.rc_difficulty_dir, predict_test=False)
        with np.load(layout.rc_difficulty_dir / f"{model}__{variant_tag(tag, rc.pool_mult)}__s{seed}.npz") as d:
            p_held = d["p_train"]
        order = [(c, Path(x).name) for c in classes for x in held_paths[c]]
        if len(order) != len(p_held):
            raise RuntimeError(f"fold {k}: {len(p_held)} dự đoán cho {len(order)} ảnh")
        prob.update({key: float(v) for key, v in zip(order, p_held)})
    out = {}
    for c in classes:
        p = np.array([prob[(c, f)] for f in ctx.split[c]["train"]])
        p_true = p if ctx.class_idx(c) == 1 else 1.0 - p
        out[c] = -np.log(np.clip(p_true, 1e-6, 1.0))
        log.info("Độ khó lớp %s: trung vị %.3f | P95 %.3f | sai (p_đúng < 0,5) %.1f %%", c, np.median(out[c]),
                 np.percentile(out[c], 95), 100 * np.mean(p_true < 0.5))
    np.savez(layout.rc_difficulty_npz, **out)
    return out


def hard(cfg: Config, model: str, seeds: list[int] | None = None) -> None:
    """A7: độ khó -> dò ρ (hoà -> ρ nhỏ hơn, gần A6) trên VAL -> chọn + train A7 với ρ đã khoá."""
    from ...data.variants import variant_tag
    from ...models.classifiers import resolve_model_name

    ctx = Context.create(cfg, f"rc-hard:{model}")
    init_tensorflow(cfg)
    layout, rc = ctx.layout, cfg.rc
    if not layout.rc_params_json.exists():
        raise RuntimeError(f"Chưa khoá tham số A6 ({layout.rc_params_json}) -> chạy `dass rc-search` trước")
    diff = difficulty(cfg, ctx)
    # độ khó phải cùng thứ tự với ảnh thật trong rc_cache.npz (trọng số gán theo vị trí)
    with np.load(layout.rc_cache_npz, allow_pickle=False) as cache:
        cached = [str(n) for n in cache["train_names"]]
    expected = [f"{c}/{f}" for c in cfg.data.class_names for f in ctx.split[c]["train"]]
    if cached != expected or any(len(diff[c]) != len(ctx.split[c]["train"]) for c in cfg.data.class_names):
        raise RuntimeError("Thứ tự ảnh thật trong rc_cache.npz khác split hiện tại -> không gán được độ khó")
    base = locked_params(cfg, layout)
    saved = read_json(layout.rc_hard_json)
    if saved:
        rho = float(saved["rho"])
        log.info("Đã khoá ρ = %g (%s)", rho, layout.rc_hard_json)
    else:
        s_model, s_seed = resolve_model_name(rc.search_model), rc.search_seed
        best, best_ap, rows = None, -np.inf, []
        for r in sorted(rc.rho_grid):
            cand = replace(base, rho=float(r))
            suffix = f"__rho_rho{r:g}"
            vtag = variant_tag(f"{RC_DASS_HARD}{suffix}", rc.pool_mult)
            if not (layout.rc_search_pred_dir / f"{s_model}__{vtag}__s{s_seed}.npz").exists():
                sel = select(cfg, cand, (RC_DASS_HARD,), f"search__rho__rho{r:g}", ctx=ctx, difficulty=diff)
                _train(cfg, ctx, s_model, [s_seed], _specs(ctx, sel, [RC_DASS_HARD], suffix),
                       pred_dir=layout.rc_search_pred_dir, predict_test=False)
            ap = _val_ap(layout.rc_search_pred_dir, s_model, vtag, s_seed)
            log.info("[rho] ρ = %g -> val AP = %.4f", r, ap)
            rows.append({"phase": "rho", "method": RC_DASS_HARD, **cand.__dict__, "val_ap": ap})
            if ap > best_ap:
                best, best_ap = float(r), ap
        save_metrics(layout, "rc_hard_search", pd.DataFrame(rows))
        write_json_atomic(layout.rc_hard_json, {"rho": best, "val_ap": best_ap, "rho_grid": list(rc.rho_grid),
                                                "difficulty_folds": rc.difficulty_folds, "clip_percentile": 95.0,
                                                "search_model": s_model, "search_seed": s_seed})
        rho = best
        log.info("Khoá ρ = %g (val AP = %.4f) -> %s", rho, best_ap, layout.rc_hard_json)
    sel = select(cfg, replace(base, rho=rho), (RC_DASS_HARD,), "final_hard", ctx=ctx, difficulty=diff)
    _train(cfg, ctx, model, seeds or cfg.classifier.seeds, _specs(ctx, sel, [RC_DASS_HARD]))



# --------------------------------------------------------------------------------------------------- gate AUM (§5.4e)
def _aum_items(cfg: Config, ctx: Context):
    """Ảnh thật train + pool đã qua NC (cả hai lớp, KHÔNG gate m), theo thứ tự cố định."""
    from ..pool import resolve_pool

    layout, rc, classes = ctx.layout, cfg.rc, cfg.data.class_names
    if not layout.rc_cache_npz.exists():
        raise RuntimeError(f"Chưa có {layout.rc_cache_npz} -> chạy `dass rc-prepare` trước")
    confirmed = read_json(layout.rc_nc_confirmed)
    if confirmed is None:
        raise RuntimeError(f"Chưa xác minh ảnh nghi vấn gần trùng: tạo {layout.rc_nc_confirmed}")
    cache = np.load(layout.rc_cache_npz, allow_pickle=False)
    sizes = pool_size(ctx, rc.pool_mult)
    n_cls = len(classes)
    paths: list[str] = []
    labels, is_real, cls_of, pos_in_cls = [], [], [], []
    pool_keep: dict[str, np.ndarray] = {}
    for c in classes:
        y = ctx.class_idx(c)
        real = ctx.train_paths[c]
        if len(real) != len(cache[f"{c}__real_logit"]):
            raise RuntimeError(f"Lớp {c}: số ảnh thật khác rc_cache.npz")
        names = [str(n) for n in cache[f"{c}__pool_names"]]
        by_name = {Path(p).name: p for p in resolve_pool(ctx, c, sizes[c], cfg.generator.gen_seed + 7919 * y,
                                                         False, label="_rc", data_dir=ctx.layout.rc_data_dir).final}
        r = NCResult(tau=float(cache["tau"]), nn_dist=cache[f"{c}__nc_dist"], nn_index=cache[f"{c}__nc_index"],
                     pixel_duplicate=cache[f"{c}__nc_pixel"], suspect=cache[f"{c}__nc_suspect"],
                     pool_duplicate_of=cache[f"{c}__nc_dup_of"])
        idx = {n: i for i, n in enumerate(names)}
        pool_keep[c] = r.keep({idx[n] for n in confirmed.get(c, [])})
        for i, p in enumerate(real):
            paths.append(p)
            labels.append(y), is_real.append(True), cls_of.append(c), pos_in_cls.append(i)
        for i in np.flatnonzero(pool_keep[c]):
            paths.append(by_name[names[i]])
            labels.append(y), is_real.append(False), cls_of.append(c), pos_in_cls.append(int(i))
    labels_a, real_a = np.array(labels), np.array(is_real)
    cls_a, pos_a = np.array(cls_of), np.array(pos_in_cls)
    if sorted(set(labels_a.tolist())) != list(range(n_cls)):     # lớp giả = n_cls phải không trùng lớp thật
        raise ValueError(f"Nhãn lớp phải là 0..{n_cls - 1}, nhận {sorted(set(labels_a.tolist()))}")
    n = len(paths)
    return dict(paths=paths, labels=labels_a, real=real_a, cls=cls_a, pos=pos_a, pool_keep=pool_keep, cache=cache,
                n=n, n_cls=n_cls)


def _aum_report(cfg: Config, ctx: Context, it: dict, keep: np.ndarray, a_final: np.ndarray, report: dict,
                out: dict, exclude: np.ndarray | None = None) -> None:
    """Kiểm tra chỉ trên train (không val / test) + mặt nạ ảnh sinh đủ điều kiện theo pool."""
    rc, cache = cfg.rc, it["cache"]
    for c in cfg.data.class_names:
        y = ctx.class_idx(c)
        syn = (it["cls"] == c) & ~it["real"]
        pk = it["pool_keep"][c]
        pool_aum = np.full(len(pk), np.nan)
        pool_aum[it["pos"][syn]] = a_final[syn]
        elig = np.zeros(len(pk), bool)
        elig[it["pos"][syn]] = keep[syn]
        elig_m = pk & (class_margin_np(cache[f"{c}__pool_logit"], y) >= rc.delta)
        real_c = (it["cls"] == c) & it["real"]
        if exclude is not None:                            # AUM-bin: bỏ ảnh thật đã đổi nhãn (mẫu ngưỡng)
            real_c &= ~exclude
        m_real = class_margin_np(cache[f"{c}__real_logit"], y)[it["pos"][real_c]]
        kept_real, hard = keep[real_c], m_real < 0
        out.update({f"{c}__pool_aum": pool_aum, f"{c}__pool_eligible": elig})
        report["classes"][c] = {
            "after_nc": int(pk.sum()), "eligible_aum": int(elig.sum()), "eligible_m": int(elig_m.sum()),
            "overlap": int((elig & elig_m).sum()), "real_kept": float(kept_real.mean()),
            "real_hard_n": int(hard.sum()), "real_hard_kept": float(kept_real[hard].mean()) if hard.any() else None}
        log.info("Lớp %s: sau NC %d | qua AUM %d | qua m ≥ 0 %d | chung %d | ảnh thật giữ %.1f %% | ảnh thật khó "
                 "(m < 0) giữ %s / %d", c, int(pk.sum()), int(elig.sum()), int(elig_m.sum()),
                 int((elig & elig_m).sum()), 100 * kept_real.mean(), report["classes"][c]["real_hard_kept"],
                 int(hard.sum()))


def aum_gate(cfg: Config) -> dict:
    """AUM theo Pleiss et al. 2020: ảnh thật train + pool đã qua NC (cả hai lớp, KHÔNG gate m); 2 lần train, mỗi lần
    N/(c+1) mẫu ngưỡng (không giao nhau) gán lớp giả; α = phân vị 99 % AUM mẫu ngưỡng của lần đó. Mỗi mẫu được chấm ở
    lần nó KHÔNG là mẫu ngưỡng. Ghi rc_aum.npz + rc_aum.json. Chỉ train — không dự đoán val / test."""
    from ...engine.aum import train_aum
    from ...models.classifiers import resolve_model_name
    from ...selection.aum import aum, threshold, threshold_sets, with_fake_class

    ctx = Context.create(cfg, "rc-aum")
    init_tensorflow(cfg)
    layout, rc = ctx.layout, cfg.rc
    it = _aum_items(cfg, ctx)
    paths, labels_a, real_a, n, n_cls = it["paths"], it["labels"], it["real"], it["n"], it["n_cls"]
    sets = threshold_sets(n, n_cls, seed=cfg.seed, runs=2)
    log.info("AUM: %d ảnh thật + %d ảnh sinh (sau NC); 2 lần train, mỗi lần %d mẫu ngưỡng (lớp giả)",
             int(real_a.sum()), int((~real_a).sum()), len(sets[0]))
    model = resolve_model_name(rc.search_model)
    a_final, alpha_of = np.full(n, np.nan), np.full(n, np.nan)
    out: dict[str, np.ndarray] = {"labels": labels_a, "is_real": real_a}
    report: dict = {"runs": [], "classes": {}}
    for r_i, thr in enumerate(sets):
        lab = with_fake_class(labels_a, thr, n_cls)
        hist = train_aum(cfg, model, paths, lab, n_cls + 1, rc.search_seed + r_i, ctx.channels,
                         layout.rc_aum_dir / f"run{r_i}")
        a = aum(hist, lab)
        alpha = threshold(a, thr)
        scored = np.setdiff1d(np.arange(n), thr)
        if r_i == 0:                                   # lần 1 chấm mọi mẫu không ngưỡng; lần 2 chấm mẫu ngưỡng lần 1
            a_final[scored], alpha_of[scored] = a[scored], alpha
        else:
            a_final[sets[0]], alpha_of[sets[0]] = a[sets[0]], alpha
        out.update({f"run{r_i}__aum": a, f"run{r_i}__threshold_idx": thr, f"run{r_i}__alpha": np.array(alpha)})
        report["runs"].append({"alpha": alpha, "threshold_n": len(thr),
                               "flagged_rate": float(np.mean(a[scored] <= alpha))})
        log.info("Lần %d: α = %.3f | tỉ lệ bị đánh dấu sai nhãn %.1f %%", r_i + 1, alpha,
                 100 * report["runs"][-1]["flagged_rate"])
    keep = a_final > alpha_of                         # bài gốc §3 bước 5: AUM ≤ α -> sai nhãn
    out.update({"aum": a_final, "alpha_of": alpha_of, "keep": keep})

    _aum_report(cfg, ctx, it, keep, a_final, report, out)
    np.savez(layout.rc_aum_npz, **out)
    write_json_atomic(layout.rc_aum_npz.with_suffix(".json"), report)
    return report


def aum_gate_bin(cfg: Config) -> dict:
    """AUM-bin (§5.4e, điều chỉnh sau khi AUM chuẩn thất bại): mẫu ngưỡng = ảnh THẬT đổi nhãn (tỉ lệ `aum_bin_frac`
    mỗi lớp); sampler lớp × nguồn + augmentation; logit sigmoid; số epoch cố định; τ_c = phân vị q AUM của mẫu ngưỡng
    mang nhãn c; 1 lần train (ảnh sinh không bao giờ là mẫu ngưỡng). Tiêu chí dùng được (chỉ train): tỉ lệ loại mẫu
    ngưỡng giữ ngoài (hai nửa) ≥ 0,8 và ảnh thật đúng nhãn bị loại ≤ 0,2 mỗi lớp."""
    from ...engine.aum import train_aum
    from ...models.classifiers import resolve_model_name
    from ...selection.aum import binary_aum, class_thresholds, flip, flip_sets, heldout_recall, keep_mask

    ctx = Context.create(cfg, "rc-aum-bin")
    init_tensorflow(cfg)
    layout, rc = ctx.layout, cfg.rc
    it = _aum_items(cfg, ctx)
    if it["n_cls"] != 2:
        raise ValueError("AUM-bin chỉ cho bài toán nhị phân")
    labels, real, n = it["labels"], it["real"], it["n"]
    idx = flip_sets(labels, real, rc.aum_bin_frac, seed=cfg.seed)
    lab = flip(labels, idx)
    is_thr = np.zeros(n, bool)
    is_thr[idx] = True
    groups = [np.flatnonzero((lab == y) & (real if src == "real" else ~real))
              for y in (0, 1) for src in ("real", "synth")]
    steps = math.ceil(int(real.sum()) / cfg.classifier.batch_size)
    log.info("AUM-bin: %d ảnh thật (%d đổi nhãn) + %d ảnh sinh | %d + %d epoch | %d bước / epoch", int(real.sum()),
             len(idx), int((~real).sum()), rc.aum_bin_head_epochs, rc.aum_bin_ft_epochs, steps)
    hist = train_aum(cfg, resolve_model_name(rc.search_model), it["paths"], lab, 1, rc.search_seed, ctx.channels,
                     layout.rc_aum_bin_dir, epochs=(rc.aum_bin_head_epochs, rc.aum_bin_ft_epochs), groups=groups,
                     steps=steps)
    a = binary_aum(hist, lab)
    tau = class_thresholds(a, lab, idx, rc.aum_bin_quantile)
    keep = keep_mask(a, lab, tau)
    recall = heldout_recall(a, lab, idx, rc.aum_bin_quantile, seed=cfg.seed)
    clean = real & ~is_thr
    clean_flag = {c: float(1 - keep[clean & (it["cls"] == c)].mean()) for c in cfg.data.class_names}
    ok = recall >= 0.8 and all(v <= 0.2 for v in clean_flag.values())
    report: dict = {"tau": {str(k): v for k, v in tau.items()}, "heldout_flip_rejected": recall,
                    "clean_real_flagged": clean_flag, "criteria_met": bool(ok), "classes": {},
                    "epochs": [rc.aum_bin_head_epochs, rc.aum_bin_ft_epochs], "quantile": rc.aum_bin_quantile,
                    "frac": rc.aum_bin_frac}
    out: dict[str, np.ndarray] = {"logits": hist, "aum": a, "assigned": lab, "labels": labels, "is_real": real,
                                  "threshold_idx": idx, "keep": keep, "tau": np.array([tau[0], tau[1]])}
    log.info("τ: lớp 0 = %.3f | lớp 1 = %.3f | mẫu ngưỡng giữ ngoài bị loại %.1f %% | ảnh thật đúng nhãn bị loại %s",
             tau[0], tau[1], 100 * recall, {c: f"{100 * v:.1f} %" for c, v in clean_flag.items()})
    _aum_report(cfg, ctx, it, keep, a, report, out, exclude=is_thr)
    log.info("Tiêu chí dùng được (≥ 80 %% / ≤ 20 %%): %s", "ĐẠT" if ok else "KHÔNG ĐẠT")
    np.savez(layout.rc_aum_bin_npz, **out)
    write_json_atomic(layout.rc_aum_bin_npz.with_suffix(".json"), report)
    return report


def aum_train(cfg: Config, model: str, seeds: list[int] | None = None, binary: bool = False) -> None:
    """A0 / A6 với gate AUM (§5.4e): cùng phần chọn với A0 / A6 (η μ σ α đã khoá), gate = AUM > τ thay cho m ≥ 0.
    `binary`: dùng AUM-bin (rc_aum_bin.npz, mã A0_random_aumb / A6_dass_rc_aumb); AUM-bin phải đạt tiêu chí."""
    ctx = Context.create(cfg, f"rc-aum-train:{model}")
    init_tensorflow(cfg)
    layout = ctx.layout
    npz, methods = (layout.rc_aum_bin_npz, RC_AUMB_METHODS) if binary else (layout.rc_aum_npz, RC_AUM_METHODS)
    if not npz.exists():
        raise RuntimeError(f"Chưa có {npz} -> chạy `dass rc-aum{' --bin' if binary else ''}` trước")
    if binary and not read_json(npz.with_suffix(".json")).get("criteria_met"):
        raise RuntimeError(f"AUM-bin KHÔNG đạt tiêu chí dùng được ({npz.with_suffix('.json')}) -> không train")
    with np.load(npz) as z:
        override = {c: z[f"{c}__pool_eligible"].astype(bool) for c in cfg.data.class_names}
    inv = {base: new for new, base in methods.items()}
    sel = select(cfg, methods=tuple(methods.values()), name="final_aumb" if binary else "final_aum", ctx=ctx,
                 gate_override=override, rename=inv)
    _train(cfg, ctx, model, seeds or cfg.classifier.seeds, _specs(ctx, sel, list(methods)))


def cal_train(cfg: Config, model: str, seeds: list[int] | None = None) -> None:
    """§5.4f: A0 / A6 với gate hiệu chỉnh theo ảnh thật (m ≥ phân vị ε của m ảnh thật train cùng lớp)."""
    ctx = Context.create(cfg, f"rc-cal-train:{model}")
    init_tensorflow(cfg)
    layout, eps = ctx.layout, cfg.rc.cal_eps
    with np.load(layout.rc_cache_npz, allow_pickle=False) as cache:
        override, info = {}, {}
        for c in cfg.data.class_names:
            y = ctx.class_idx(c)
            g, tau = calibrated_gate(cache[f"{c}__pool_logit"], cache[f"{c}__real_logit"], y, eps)
            old = class_margin_np(cache[f"{c}__pool_logit"], y) >= cfg.rc.delta
            override[c] = g
            info[c] = {"tau": tau, "pass_cal": int(g.sum()), "pass_m0": int(old.sum()), "added": int((g & ~old).sum())}
            log.info("Lớp %s: τ = %.3f (ε = %g) | qua gate hiệu chỉnh %d | qua m ≥ 0 %d | thêm %d (trước NC)", c, tau,
                     eps, int(g.sum()), int(old.sum()), int((g & ~old).sum()))
    write_json_atomic(layout.data_dir / "rc_cal_gate.json", {"eps": eps, "classes": info})
    inv = {base: new for new, base in RC_CAL_METHODS.items()}
    sel = select(cfg, methods=tuple(RC_CAL_METHODS.values()), name="final_cal", ctx=ctx, gate_override=override,
                 rename=inv)
    _train(cfg, ctx, model, seeds or cfg.classifier.seeds, _specs(ctx, sel, list(RC_CAL_METHODS)))


def class_margin_np(logit: np.ndarray, y: int) -> np.ndarray:
    return np.asarray(logit, dtype=np.float64) * (1.0 if y == 1 else -1.0)
