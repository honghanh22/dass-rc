"""Loss cho baseline xử lý mất cân bằng bằng hàm mất mát (§5.4l), dùng với head Dense(1, sigmoid).

- `bce`: binary cross-entropy (mọi phương pháp khác).
- `focal`: focal loss (Lin et al., 2017), γ = 2, KHÔNG trọng số α (α tương đương class weight, đã có ở B1).
- `logit_adj`: logit-adjusted loss (Menon et al., 2021), τ = 1: train trên logit z + τ·log(π / (1 − π)), π = tỉ lệ lớp
  dương của tập train; dự đoán dùng z gốc (sigmoid của model) -> ngưỡng 0,5 tương ứng quyết định cân bằng lớp.
Tham số lấy theo bài gốc, KHÔNG dò trên val.
"""

from __future__ import annotations

import math

import tensorflow as tf

LOSSES = ("bce", "focal", "logit_adj")
FOCAL_GAMMA = 2.0
LOGIT_ADJ_TAU = 1.0
_EPS = 1e-7


def logit_adjusted_bce(prior_pos: float, tau: float = LOGIT_ADJ_TAU):
    if not 0.0 < prior_pos < 1.0:
        raise ValueError(f"prior lớp dương phải trong (0, 1): {prior_pos}")
    shift = tau * math.log(prior_pos / (1.0 - prior_pos))

    def loss(y_true, y_pred):
        p = tf.clip_by_value(tf.cast(y_pred, tf.float32), _EPS, 1.0 - _EPS)
        z = tf.math.log(p) - tf.math.log1p(-p) + shift      # logit từ sigmoid, cộng độ lệch theo prior
        y = tf.cast(y_true, tf.float32)
        return tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z), axis=-1)

    loss.__name__ = "logit_adjusted_bce"
    return loss


def make_loss(name: str, prior_pos: float | None = None):
    if name == "bce":
        return "binary_crossentropy"
    if name == "focal":
        return tf.keras.losses.BinaryFocalCrossentropy(gamma=FOCAL_GAMMA, apply_class_balancing=False)
    if name == "logit_adj":
        if prior_pos is None:
            raise ValueError("logit_adj cần prior lớp dương của tập train")
        return logit_adjusted_bce(prior_pos)
    raise ValueError(f"loss không hợp lệ: {name} (chọn {LOSSES})")
