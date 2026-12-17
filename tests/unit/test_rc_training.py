import numpy as np
import pytest
from sklearn.metrics import matthews_corrcoef

from dass.data.variants import assemble_variant, class_source_groups, count_real_train
from dass.evaluation.classification import max_mcc_threshold
from dass.evaluation.statistics import paired_bootstrap_auc


def test_max_mcc_threshold_beats_every_other_candidate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, 200), 0, 1)
    t = max_mcc_threshold(y, p)
    best = matthews_corrcoef(y, p >= t)
    assert all(matthews_corrcoef(y, p >= c) <= best + 1e-12 for c in np.unique(p))


def test_max_mcc_threshold_tie_prefers_higher_sensitivity():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert max_mcc_threshold(y, p) == pytest.approx(0.8)        # mọi t ∈ (0.2, 0.8] cùng MCC = 1 -> t lớn nhất


def test_bootstrap_ap_metric():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(80), np.ones(20)].astype(int)
    good, bad = y + rng.normal(0, 0.5, 100), rng.random(100)
    obs, lo, hi, pv = paired_bootstrap_auc(y, good, bad, 300, 0, metric="pr_auc")
    assert obs > 0 and lo > 0 and pv < 0.05
    with pytest.raises(KeyError):
        paired_bootstrap_auc(y, good, bad, 10, 0, metric="nope")


@pytest.fixture
def split_dirs(tmp_path):
    pp = tmp_path / "pp"
    split = {}
    for c, n in (("neg", 6), ("pos", 2)):
        (pp / c).mkdir(parents=True)
        files = [f"{c}{i}.png" for i in range(n)]
        for f in files:
            (pp / c / f).write_bytes(b"x")
        split[c] = {"train": files[:-1], "val": files[-1:], "test": []}
    synth = {}
    for c in ("neg", "pos"):
        d = tmp_path / "pool" / c
        d.mkdir(parents=True)
        synth[c] = []
        for i in range(3):
            (d / f"s{i}.png").write_bytes(b"y")
            synth[c].append(str(d / f"s{i}.png"))
    return tmp_path, pp, split, synth


def test_assemble_synth_by_class_and_groups(split_dirs):
    root, pp, split, synth = split_dirs
    out = root / "v"
    counts = assemble_variant(out, pp, split, "pos", synth_by_class=synth)
    assert counts["train"] == {"neg": 5 + 3, "pos": 1 + 3} and counts["val"] == {"neg": 1, "pos": 1}
    groups = class_source_groups(out / "train", ["neg", "pos"])
    assert [(g[0], g[1], len(g[2])) for g in groups] == [(0, "real", 5), (0, "synth", 3), (1, "real", 1),
                                                       (1, "synth", 3)]
    assert count_real_train(out / "train", ["neg", "pos"]) == 6
    with pytest.raises(ValueError):
        assemble_variant(root / "w", pp, split, "pos", synth_paths=synth["pos"], synth_by_class=synth)


def test_groups_reject_missing_source(split_dirs):
    root, pp, split, synth = split_dirs
    out = root / "v2"
    assemble_variant(out, pp, split, "pos", synth_by_class={"pos": synth["pos"]})
    with pytest.raises(ValueError, match="rỗng"):
        class_source_groups(out / "train", ["neg", "pos"])


def test_two_thresholds_selects_on_val_and_applies_to_test():
    from dass.evaluation.classification import binary_metrics, metrics_at_two_thresholds
    y_val, p_val = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])   # t* val = 0.3
    y_te, p_te = np.array([0, 1, 0, 1]), np.array([0.25, 0.35, 0.6, 0.9])
    m = metrics_at_two_thresholds(y_val, p_val, y_te, p_te)
    assert m["thr_valmcc"] == pytest.approx(0.3)
    ref = binary_metrics(y_te, p_te, 0.3)
    assert m["mcc_valmcc"] == pytest.approx(ref["mcc"]) and m["sensitivity_valmcc"] == 1.0
    ref05 = binary_metrics(y_te, p_te, 0.5)
    for k in ("sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "mcc"):
        assert m[f"{k}_t05"] == pytest.approx(ref05[k])
    # đổi test không làm đổi ngưỡng (ngưỡng chỉ phụ thuộc val)
    assert metrics_at_two_thresholds(y_val, p_val, 1 - y_te, p_te[::-1])["thr_valmcc"] == m["thr_valmcc"]


def test_two_thresholds_boundary_uses_ge():
    # xác suất test đúng bằng ngưỡng phải tính là dương (p >= t), ở cả ngưỡng val và 0,5
    from dass.evaluation.classification import metrics_at_two_thresholds
    y_val, p_val = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])   # t* val = 0.3
    y_te, p_te = np.array([1, 1, 0, 0]), np.array([0.3, 0.5, 0.29, 0.49995])
    m = metrics_at_two_thresholds(y_val, p_val, y_te, p_te)
    assert m["sensitivity_valmcc"] == 1.0 and m["specificity_valmcc"] == 0.5
    assert m["sensitivity_t05"] == 0.5 and m["specificity_t05"] == 1.0


def test_max_mcc_threshold_single_class_val_and_empty():
    p = np.array([0.2, 0.5, 0.7])
    assert max_mcc_threshold(np.ones(3, int), p) == pytest.approx(0.2)    # toàn dương -> t = min(p)
    assert max_mcc_threshold(np.zeros(3, int), p) == pytest.approx(0.7)   # toàn âm -> t = max(p)
    assert max_mcc_threshold(np.array([], int), np.array([])) == 0.5


def test_sens_at_spec_counts_fp_exactly():
    # 10 âm, 1 FP được phép ở spec 0,9: điểm FPR đúng bằng 0,1 phải được tính (1 - 0,9 = 0,0999... trên float)
    from dass.evaluation.classification import sens_at_spec
    y = np.array([0] * 10 + [1] * 4)
    p = np.array([0.1] * 8 + [0.6, 0.95] + [0.9, 0.8, 0.7, 0.2])
    assert sens_at_spec(y, p, 0.90) == 0.75   # cách cũ (fpr <= 1 - 0.9) cho 0.0
    assert sens_at_spec(y, p, 0.95) == 0.0


def test_cluster_bootstrap_identical_scores_and_cluster_width():
    from dass.evaluation.statistics import paired_bootstrap_auc, paired_cluster_bootstrap
    rng = np.random.default_rng(0)
    y = np.tile([0, 0, 0, 1], 50)
    p = rng.random(200) * 0.5 + y * 0.3
    d, lo, hi, pv, sk = paired_cluster_bootstrap(y, p, p, np.arange(200) // 10, 200, 1)
    assert d == 0 and lo == 0 and hi == 0 and pv == 1.0 and sk == 0
    # cụm lớn (ảnh trong cụm tương quan) -> CI theo cụm rộng hơn CI theo ảnh
    cl = np.arange(200) // 40
    q = p + np.where(cl % 2 == 0, 0.2, -0.2) * y
    _, lo_i, hi_i, _ = paired_bootstrap_auc(y, q, p, 300, 1, "pr_auc")
    _, lo_c, hi_c, _, _ = paired_cluster_bootstrap(y, q, p, cl, 300, 1)
    assert hi_c - lo_c > hi_i - lo_i


def test_sigw_choose_requires_strict_improvement_over_locked():
    """§5.4x: σ mới chỉ được chọn khi val AP HƠN HẲN cấu hình đã khoá; hoà -> σ nhỏ hơn."""
    from dass.pipeline.stages.rc import sigw_choose
    assert sigw_choose(0.50, {3.0: 0.49, 4.0: 0.48}) is None
    assert sigw_choose(0.50, {3.0: 0.50, 4.0: 0.50}) is None
    assert sigw_choose(0.50, {3.0: 0.52, 4.0: 0.52}) == 3.0
    assert sigw_choose(0.50, {3.0: 0.51, 4.0: 0.53}) == 4.0


def test_sigw_paths_are_separate_from_main_tables(tmp_path):
    from dass.config import load_config
    from dass.config.paths import Layout
    cfg = load_config(["configs/server/rsna_pneumonia_rc.yaml"])
    assert cfg.rc.sigw_grid == [3.0, 4.0]
    lay = Layout(cfg)
    assert lay.rc_sigw_pred_dir != lay.pred_dir and lay.rc_sigw_pred_dir.name == "predictions_sigw"
    assert lay.rc_sigw_json.parent == lay.rc_params_json.parent
