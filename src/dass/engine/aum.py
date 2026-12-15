"""Train bộ chấm AUM (METHOD_RC §5.4e, theo Pleiss et al. 2020): head softmax c+1 lớp (thêm lớp giả cho mẫu ngưỡng),
lấy mẫu đều trên toàn bộ dữ liệu (một epoch = một lượt), có augmentation, số epoch cố định (không dừng sớm, không
dùng val). Logit trước softmax của mọi mẫu được ghi sau mỗi epoch. Train tiếp được theo epoch nếu bị ngắt (trọng số +
lịch sử logit; optimizer khởi tạo lại).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..config import Config
from ..data.loaders import make_augmenter, paths_dataset, to_backbone_input
from ..models.classifiers import build_model
from ..utils import save_npz_atomic
from .trainer import _unfreeze

log = logging.getLogger(__name__)


def _logit_model(model_name: str, cfg: Config, n_out: int):
    """Cùng backbone + pooling + dropout như classifier, thay Dense sigmoid bằng Dense(n_out) logit."""
    model, base, preprocess = build_model(model_name, cfg.classifier)
    features = model.layers[-2].output                      # đầu ra Dropout
    out = tf.keras.layers.Dense(n_out, dtype="float32", name="aum_logits")(features)
    new = tf.keras.Model(model.inputs, out)
    if hasattr(model, "_dass_jit_compile"):
        new._dass_jit_compile = model._dass_jit_compile
    return new, base, preprocess


def _train_ds(paths, labels, cfg: Config, channels: int, preprocess, seed: int) -> tf.data.Dataset:
    size, batch = cfg.classifier.size, cfg.classifier.batch_size
    aug = make_augmenter(seed, cfg.data.augment_profile)

    def _load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=channels, expand_animations=False)
        img = tf.image.resize(img, [size, size])
        img.set_shape([size, size, channels])
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((list(paths), np.asarray(labels, dtype=np.int32)))
    ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True).repeat()
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y))
    ds = ds.map(lambda x, y: (preprocess(to_backbone_input(x)), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def _balanced_ds(paths, labels, groups: list[np.ndarray], cfg: Config, channels: int, preprocess,
                 seed: int) -> tf.data.Dataset:
    """AUM-bin: sampler lớp × nguồn (mỗi batch đúng batch / G ảnh của mỗi nhóm, như `class_source_dataset`) + augmentation;
    nhãn float (B, 1) cho sigmoid."""
    size, batch = cfg.classifier.size, cfg.classifier.batch_size
    if batch % len(groups):
        raise ValueError(f"batch_size {batch} phải chia hết cho số nhóm ({len(groups)})")
    aug = make_augmenter(seed, cfg.data.augment_profile)

    def _load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=channels, expand_animations=False)
        img = tf.image.resize(img, [size, size])
        img.set_shape([size, size, channels])
        return img, label

    parts = []
    for g, idx in enumerate(groups):
        if len(idx) == 0:
            raise ValueError(f"nhóm {g} rỗng")
        ds = tf.data.Dataset.from_tensor_slices(([paths[i] for i in idx],
                                                 np.asarray(labels, np.float32)[idx].reshape(-1, 1)))
        parts.append(ds.shuffle(len(idx), seed=seed + g, reshuffle_each_iteration=True).repeat()
                     .map(_load, num_parallel_calls=tf.data.AUTOTUNE))
    ds = tf.data.Dataset.choose_from_datasets(parts, tf.data.Dataset.range(len(groups)).repeat())
    ds = ds.batch(batch, drop_remainder=True)
    ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y))
    ds = ds.map(lambda x, y: (preprocess(to_backbone_input(x)), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def train_aum(cfg: Config, model_name: str, paths: list[str], labels: np.ndarray, n_out: int, seed: int,
              channels: int, work_dir: Path, *, epochs: tuple[int, int] | None = None,
              groups: list[np.ndarray] | None = None, steps: int | None = None) -> np.ndarray:
    """labels: nhãn đã gán. n_out > 1: softmax, lớp giả = n_out − 1, lấy mẫu đều (AUM chuẩn); trả về (E, N, n_out).
    n_out = 1 (AUM-bin): logit sigmoid, sampler theo `groups`, `steps` mỗi epoch; trả về (E, N).
    `epochs` = (head, fine-tune); mặc định theo classifier."""
    clf = cfg.classifier
    head_epochs, ft_epochs = epochs or (clf.head_epochs, clf.ft_epochs)
    total = head_epochs + ft_epochs
    work_dir.mkdir(parents=True, exist_ok=True)
    state, weights = work_dir / "aum_history.npz", work_dir / "aum_last.weights.h5"
    history: list[np.ndarray] = []
    if state.exists() and weights.exists():
        with np.load(state) as z:
            history = list(z["logits"])
            same = (z["labels"].shape == np.shape(labels) and np.array_equal(z["labels"], labels)
                    and [str(x) for x in z["paths"]] == list(paths))
        if not same:
            raise RuntimeError(f"{state}: trạng thái dở dang của dữ liệu / mẫu ngưỡng KHÁC -> chuyển thư mục đi rồi chạy lại")
        if len(history) > total:
            raise RuntimeError(f"{state}: đã có {len(history)} epoch > {total} trong cấu hình")
        log.info("AUM: train tiếp từ epoch %d / %d", len(history), total)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed + len(history))
    model, base, preprocess = _logit_model(model_name, cfg, n_out)
    if history:
        model.load_weights(str(weights))
    binary = n_out == 1
    if binary:
        if groups is None or steps is None:
            raise ValueError("AUM-bin cần groups và steps")
        ds = _balanced_ds(paths, labels, groups, cfg, channels, preprocess, seed + len(history))
        loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    else:
        ds = _train_ds(paths, labels, cfg, channels, preprocess, seed + len(history))
        steps = math.ceil(len(paths) / clf.batch_size)
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    pred_ds = paths_dataset(paths, clf.size, channels, preprocess, clf.batch_size)
    jit = getattr(model, "_dass_jit_compile", "auto")
    phase = None
    for ep in range(len(history), total):
        head = ep < head_epochs
        if phase != head:
            if head:
                base.trainable = False
                opt = tf.keras.optimizers.AdamW(clf.head_lr)
            else:
                _unfreeze(base, clf)
                opt = tf.keras.optimizers.AdamW(clf.ft_lr, weight_decay=clf.weight_decay)
            model.compile(optimizer=opt, loss=loss, jit_compile=jit)
            phase = head
        model.fit(ds, epochs=1, steps_per_epoch=steps, verbose=2)
        z = model.predict(pred_ds, verbose=0).astype(np.float32)
        history.append(z[:, 0] if binary else z)
        model.save_weights(str(weights))
        save_npz_atomic(state, logits=np.stack(history), labels=np.asarray(labels), paths=np.array(paths))
        log.info("AUM epoch %d / %d xong", ep + 1, total)
    return np.stack(history)
