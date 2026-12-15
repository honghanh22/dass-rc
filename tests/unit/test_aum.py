import numpy as np
import pytest

from dass.selection.aum import aum, margin, threshold, threshold_sets, with_fake_class


def test_margin_assigned_minus_max_other():
    z = np.array([[2.0, 0.5, -1.0], [0.0, 1.0, 3.0]])
    assert np.allclose(margin(z, np.array([0, 1])), [1.5, -2.0])


def test_aum_mean_over_epochs():
    h = np.array([[[1.0, 0.0]], [[3.0, 0.0]]])
    assert np.allclose(aum(h, np.array([0])), [2.0])
    with pytest.raises(ValueError):
        aum(h[0], np.array([0]))


def test_threshold_sets_disjoint_size():
    sets = threshold_sets(30, n_classes=2, seed=0)
    assert [len(s) for s in sets] == [10, 10]
    assert not set(sets[0]) & set(sets[1])
    assert np.array_equal(sets[0], threshold_sets(30, 2, seed=0)[0])


def test_fake_class_rejects_mislabel_keeps_hard():
    rng = np.random.default_rng(0)
    n, e = 600, 10
    y_true = rng.integers(0, 2, n)
    y_obs = y_true.copy()
    y_obs[:20] = 1 - y_obs[:20]                  # sai nhãn thật sự
    hard = np.arange(20, 50)                     # khó nhưng đúng nhãn
    thr = threshold_sets(n, 2, seed=1)[0]
    lab = with_fake_class(y_obs, thr, 2)
    z = np.zeros((e, n, 3))
    strength = np.where(np.isin(np.arange(n), hard), 0.8, 3.0)
    z[:, np.arange(n), y_true] = strength        # mạng học theo nội dung thật, không học được lớp giả
    z += rng.normal(0, 0.3, z.shape)
    a = aum(z, lab)
    alpha = threshold(a, thr)
    scored = np.setdiff1d(np.arange(n), thr)
    flagged = scored[a[scored] < alpha]
    mislab = np.setdiff1d(np.arange(20), thr)
    assert np.isin(mislab, flagged).all()
    assert np.isin(np.setdiff1d(hard, thr), flagged).mean() <= 0.1


def test_aum_bin_flipped_rejected_clean_kept():
    from dass.selection.aum import binary_aum, class_thresholds, flip, flip_sets, heldout_recall, keep_mask

    rng = np.random.default_rng(0)
    n = 600
    y = (rng.random(n) < 0.3).astype(int)
    real = np.ones(n, bool)
    idx = flip_sets(y, real, 1 / 3, seed=1)
    assert abs((y[idx] == 1).sum() - int((y == 1).sum() / 3)) <= 1
    lab = flip(y, idx)
    strength = np.full(n, 3.0)
    strength[:40] = 0.8                                     # khó nhưng đúng nhãn
    z = (np.where(y == 1, 1.0, -1.0) * strength)[None] + rng.normal(0, 0.3, (10, n))
    a = binary_aum(z, lab)
    tau = class_thresholds(a, lab, idx, 99.0)
    keep = keep_mask(a, lab, tau)
    clean = np.setdiff1d(np.arange(n), idx)
    assert keep[clean].mean() >= 0.95 and keep[idx].mean() <= 0.02
    assert heldout_recall(a, lab, idx, 99.0, seed=0) >= 0.9


def test_linear_logit_history_learns_and_flags_flipped():
    from dass.selection.aum import binary_aum, class_thresholds, flip, flip_sets, keep_mask, linear_logit_history

    rng = np.random.default_rng(0)
    n, d = 900, 20
    y = (rng.random(n) < 0.4).astype(int)
    x = rng.normal(size=(n, d)) + 6.0 * y[:, None] * np.eye(d)[0]
    real = np.ones(n, bool)
    idx = flip_sets(y, real, 1 / 3, seed=1)
    lab = flip(y, idx)
    groups = [np.flatnonzero(lab == c) for c in (0, 1)]
    h = linear_logit_history(x, lab, 1, epochs=10, groups=groups, seed=0)
    assert h.shape == (10, n)
    a = binary_aum(h, lab)
    keep = keep_mask(a, lab, class_thresholds(a, lab, idx, 99.0))
    clean = np.setdiff1d(np.arange(n), idx)
    assert keep[idx].mean() <= 0.05 and keep[clean].mean() >= 0.5
    h3 = linear_logit_history(x, np.where(np.isin(np.arange(n), idx), 2, y), 3, epochs=2, seed=0)
    assert h3.shape == (2, n, 3)
