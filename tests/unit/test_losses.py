"""§5.4l: focal loss và logit-adjusted BCE (cần TensorFlow, bỏ qua nếu không có)."""

import math

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from dass.engine.losses import logit_adjusted_bce, make_loss  # noqa: E402


def _bce(y, p):
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def test_logit_adj_prior_half_equals_bce():
    y = np.array([[1.0], [0.0], [1.0]], dtype=np.float32)
    p = np.array([[0.8], [0.3], [0.1]], dtype=np.float32)
    got = float(tf.reduce_mean(logit_adjusted_bce(0.5)(y, p)))
    assert got == pytest.approx(_bce(y, p), rel=1e-5)


def test_logit_adj_shifts_logit_by_log_prior_odds():
    prior = 1 / 7
    y = np.array([[1.0]], dtype=np.float32)
    p = np.array([[0.6]], dtype=np.float32)
    z = math.log(0.6 / 0.4) + math.log(prior / (1 - prior))
    expected = -math.log(1 / (1 + math.exp(-z)))
    assert float(tf.reduce_mean(logit_adjusted_bce(prior)(y, p))) == pytest.approx(expected, rel=1e-5)


def test_make_loss_options():
    assert make_loss("bce") == "binary_crossentropy"
    assert isinstance(make_loss("focal"), tf.keras.losses.BinaryFocalCrossentropy)
    with pytest.raises(ValueError):
        make_loss("logit_adj")
    with pytest.raises(ValueError):
        make_loss("nope")
