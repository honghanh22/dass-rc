"""Kiểm tra cài đặt AUM (METHOD_RC §5.4e) bằng cách tái lập Pleiss et al. 2020 §4.1 trên CIFAR-10.

Giao thức theo bài gốc (Phụ lục A): 45.000 ảnh train, nhiễu nhãn đều 20 % (nhãn mới rút đều trong 10 lớp), ResNet-32
train TỪ ĐẦU, SGD Nesterov momentum 0,9, lr 0,1 KHÔNG giảm, weight decay 1e-4, batch 64, augmentation lật ngang + cắt
ngẫu nhiên (pad 4), 150 epoch. N/(c+1) mẫu ngưỡng gán lớp giả c+1; α = phân vị 99 %; AUM ≤ α -> sai nhãn.
Lệch bài gốc: chỉ MỘT lần train (đo precision / recall trên mẫu không ngưỡng, đủ để kiểm tra cài đặt).

AUM, mẫu ngưỡng và ngưỡng dùng CHÍNH các hàm của `dass.selection.aum`.
Kỳ vọng (bài gốc Hình 4, CIFAR-10, 20 % nhiễu): precision ≈ 0,9, recall ≈ 1,0. Tiêu chí đặt trước: precision ≥ 0,8 và
recall ≥ 0,9.

    python scripts/aum_sanity_cifar10.py --data /data/honghanh/external/cifar10/cifar-10-batches-py \\
        --out /data/honghanh/results/aum_sanity_cifar10
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from dass.selection.aum import aum, threshold, threshold_sets, with_fake_class


def load_cifar(d: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(1, 6):
        with open(d / f"data_batch_{i}", "rb") as f:
            b = pickle.load(f, encoding="bytes")
        xs.append(b[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys.append(np.array(b[b"labels"]))
    return np.concatenate(xs), np.concatenate(ys)


def resnet32(n_out: int, wd: float = 1e-4):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    reg = regularizers.l2(wd / 2)                      # L2 = weight decay 1e-4 cho SGD

    def block(x, f, s):
        y = layers.Conv2D(f, 3, s, "same", use_bias=False, kernel_regularizer=reg)(x)
        y = layers.ReLU()(layers.BatchNormalization()(y))
        y = layers.Conv2D(f, 3, 1, "same", use_bias=False, kernel_regularizer=reg)(y)
        y = layers.BatchNormalization()(y)
        if s != 1 or x.shape[-1] != f:
            x = layers.BatchNormalization()(layers.Conv2D(f, 1, s, use_bias=False, kernel_regularizer=reg)(x))
        return layers.ReLU()(layers.Add()([x, y]))

    inp = tf.keras.Input((32, 32, 3))
    x = layers.ReLU()(layers.BatchNormalization()(layers.Conv2D(16, 3, 1, "same", use_bias=False,
                                                                 kernel_regularizer=reg)(inp)))
    for f, s in ((16, 1), (32, 2), (64, 2)):
        for i in range(5):
            x = block(x, f, s if i == 0 else 1)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(n_out, dtype="float32", kernel_regularizer=reg)(x)
    return tf.keras.Model(inp, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    x, y_true = load_cifar(args.data)
    keep = rng.permutation(len(x))[:45000]             # bài gốc: tập con 45.000 ảnh
    x, y_true = x[keep], y_true[keep]
    c, n = 10, len(x)
    y_obs = y_true.copy()
    noisy = rng.random(n) < args.noise
    y_obs[noisy] = rng.integers(0, c, noisy.sum())     # nhiễu đều: nhãn rút đều trong c lớp
    mislabeled = y_obs != y_true
    thr = threshold_sets(n, c, seed=args.seed, runs=1)[0]
    lab = with_fake_class(y_obs, thr, c)

    mean = x.reshape(-1, 3).mean(0) / 255.0
    std = x.reshape(-1, 3).std(0) / 255.0
    xf = ((x / 255.0 - mean) / std).astype(np.float32)

    def aug(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_crop(tf.pad(img, [[4, 4], [4, 4], [0, 0]], mode="REFLECT"), [32, 32, 3])
        return img, label

    ds = (tf.data.Dataset.from_tensor_slices((xf, lab.astype(np.int32))).shuffle(n, seed=args.seed)
          .map(aug, num_parallel_calls=tf.data.AUTOTUNE).batch(64).prefetch(tf.data.AUTOTUNE))
    model = resnet32(c + 1)
    model.compile(optimizer=tf.keras.optimizers.SGD(0.1, momentum=0.9, nesterov=True),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    args.out.mkdir(parents=True, exist_ok=True)
    hist = []
    for ep in range(args.epochs):
        model.fit(ds, epochs=1, verbose=2)
        hist.append(model.predict(xf, batch_size=1024, verbose=0).astype(np.float16))
        if (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
            a = aum(np.stack(hist).astype(np.float32), lab)
            alpha = threshold(a, thr)
            scored = np.setdiff1d(np.arange(n), thr)
            flag = a[scored] <= alpha
            mis = mislabeled[scored]
            prec = float((flag & mis).sum() / max(flag.sum(), 1))
            rec = float((flag & mis).sum() / max(mis.sum(), 1))
            res = {"epochs": ep + 1, "alpha": alpha, "precision": prec, "recall": rec,
                   "flagged_rate": float(flag.mean()), "mislabeled_rate": float(mis.mean()),
                   "criteria_met": bool(prec >= 0.8 and rec >= 0.9), "noise": args.noise, "seed": args.seed}
            print(json.dumps(res), flush=True)
            (args.out / "result.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(args.out / "aum.npz", aum=a, labels=lab, y_true=y_true, y_obs=y_obs, threshold_idx=thr)


if __name__ == "__main__":
    main()
