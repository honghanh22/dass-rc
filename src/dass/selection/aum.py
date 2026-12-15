"""AUM + mẫu ngưỡng (Pleiss et al., NeurIPS 2020, arXiv 2001.10528, §3); chỉ numpy.

- Biên M(x, y) = z_y − max_{i≠y} z_i (logit trước softmax, Eq. 1); AUM = trung bình theo epoch (Eq. 2).
- Mẫu ngưỡng: N/(c+1) mẫu ngẫu nhiên gán vào LỚP GIẢ c+1 (thêm một nơ-ron đầu ra).
- Hai lần train với hai bộ mẫu ngưỡng KHÔNG giao nhau, để mọi mẫu được chấm ở lần nó không là mẫu ngưỡng.
- Ngưỡng CHUNG α = phân vị 99 % AUM của mẫu ngưỡng; AUM < α -> coi là sai nhãn.
"""
from __future__ import annotations

import numpy as np


def margin(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """logits (..., N, K), labels (N,) -> biên (..., N)."""
    z = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    if z.shape[-2] != len(labels) or labels.min() < 0 or labels.max() >= z.shape[-1]:
        raise ValueError(f"logits {z.shape} không khớp nhãn (N = {len(labels)})")
    n = np.arange(len(labels))
    assigned = z[..., n, labels]
    other = z.copy()
    other[..., n, labels] = -np.inf
    return assigned - other.max(axis=-1)


def aum(logit_history: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """logit_history (E, N, K) = logit sau mỗi epoch -> AUM (N,)."""
    h = np.asarray(logit_history)
    if h.ndim != 3 or h.shape[0] == 0:
        raise ValueError(f"logit_history phải có dạng (E, N, K), nhận {h.shape}")
    return margin(h, labels).mean(axis=0)


def threshold_sets(n: int, n_classes: int, seed: int, runs: int = 2) -> list[np.ndarray]:
    """`runs` bộ mẫu ngưỡng không giao nhau, mỗi bộ ⌊N / (c+1)⌋ mẫu."""
    k = n // (n_classes + 1)
    if k * runs > n:
        raise ValueError("không đủ mẫu cho các bộ ngưỡng không giao nhau")
    perm = np.random.default_rng(seed).permutation(n)
    return [np.sort(perm[r * k:(r + 1) * k]) for r in range(runs)]


def with_fake_class(labels: np.ndarray, idx: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.asarray(labels, dtype=int).copy()
    out[idx] = n_classes          # lớp giả c+1 (chỉ số c, đếm từ 0)
    return out


def threshold(aum_values: np.ndarray, threshold_idx: np.ndarray, q: float = 99.0) -> float:
    return float(np.percentile(np.asarray(aum_values)[threshold_idx], q))


# ------------------------------------------------------------------------------------- AUM-bin (§5.4e, điều chỉnh)
# Bài gốc §4.5: với nhiễu có hệ thống (nhị phân: chỉ một lớp "kia") nên dựng mẫu ngưỡng riêng cho kiểu nhiễu này.
# Mẫu ngưỡng = ảnh THẬT đổi nhãn sang lớp kia; τ_c = phân vị q AUM của mẫu ngưỡng mang nhãn (đã đổi) c.
def binary_margin(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Logit sigmoid z (…, N): lớp 1 -> z, lớp 0 -> −z (= z_y − z_khác với hai logit (z, 0))."""
    labels = np.asarray(labels)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels phải là 0 / 1")
    return np.asarray(logits, dtype=np.float64) * np.where(labels == 1, 1.0, -1.0)


def binary_aum(logit_history: np.ndarray, labels: np.ndarray) -> np.ndarray:
    h = np.asarray(logit_history)
    if h.ndim != 2 or h.shape[1] != len(labels) or h.shape[0] == 0:
        raise ValueError(f"logit_history phải có dạng (E, {len(labels)}), nhận {h.shape}")
    return binary_margin(h, labels).mean(axis=0)


def flip_sets(labels: np.ndarray, is_real: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Chỉ số ảnh thật đổi nhãn: mỗi lớp ⌊frac · N_c^thật⌋ ảnh (seed cố định)."""
    labels, is_real = np.asarray(labels), np.asarray(is_real, dtype=bool)
    rng = np.random.default_rng(seed)
    out = []
    for c in (0, 1):
        idx = np.flatnonzero(is_real & (labels == c))
        k = int(frac * len(idx))
        out.append(np.sort(rng.choice(idx, size=k, replace=False)))
    return np.concatenate(out)


def flip(labels: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.asarray(labels).copy()
    out[idx] = 1 - out[idx]
    return out


def class_thresholds(aum_values: np.ndarray, assigned: np.ndarray, idx: np.ndarray, q: float) -> dict[int, float]:
    a, y = np.asarray(aum_values)[idx], np.asarray(assigned)[idx]
    if not all((y == c).any() for c in (0, 1)):
        raise ValueError("mỗi lớp cần ít nhất một mẫu ngưỡng")
    return {c: float(np.percentile(a[y == c], q)) for c in (0, 1)}


def keep_mask(aum_values: np.ndarray, assigned: np.ndarray, tau: dict[int, float]) -> np.ndarray:
    """Giữ nếu AUM > τ_{nhãn} (bài gốc §3 bước 5: AUM ≤ τ -> sai nhãn)."""
    return np.asarray(aum_values) > np.where(np.asarray(assigned) == 1, tau[1], tau[0])


def heldout_recall(aum_values: np.ndarray, assigned: np.ndarray, idx: np.ndarray, q: float,
                   seed: int) -> float:
    """Chia mẫu ngưỡng (theo lớp) làm hai nửa: τ từ nửa này, đo tỉ lệ bị loại ở nửa kia; trung bình hai chiều."""
    rng = np.random.default_rng(seed)
    y = np.asarray(assigned)
    halves: list[list[np.ndarray]] = [[], []]
    for c in (0, 1):
        ic = rng.permutation(idx[y[idx] == c])
        halves[0].append(ic[: len(ic) // 2])
        halves[1].append(ic[len(ic) // 2:])
    a_, b_ = np.concatenate(halves[0]), np.concatenate(halves[1])
    rec = []
    for fit, ev in ((a_, b_), (b_, a_)):
        tau = class_thresholds(aum_values, y, fit, q)
        rec.append(float(1 - keep_mask(np.asarray(aum_values)[ev], y[ev], tau).mean()))
    return float(np.mean(rec))


# --------------------------------------------------------------------- AUM trên đặc trưng đóng băng (§5.4e-4)
def _group_sampler(groups: list[np.ndarray], per_group: int, rng: np.random.Generator):
    """Lấy luân phiên `per_group` chỉ số từ mỗi nhóm; mỗi nhóm xáo lại sau mỗi lượt (như sampler lớp × nguồn)."""
    queues = [rng.permutation(g) for g in groups]
    pos = [0] * len(groups)
    while True:
        out = []
        for i, g in enumerate(groups):
            take = []
            while len(take) < per_group:
                if pos[i] >= len(queues[i]):
                    queues[i], pos[i] = rng.permutation(g), 0
                k = min(per_group - len(take), len(queues[i]) - pos[i])
                take.extend(queues[i][pos[i]:pos[i] + k])
                pos[i] += k
            out.extend(take)
        yield np.asarray(out)


def linear_logit_history(x: np.ndarray, labels: np.ndarray, n_out: int, *, epochs: int = 30, lr: float = 0.1,
                         momentum: float = 0.9, weight_decay: float = 1e-4, batch: int = 64, seed: int = 0,
                         groups: list[np.ndarray] | None = None) -> np.ndarray:
    """Head tuyến tính train bằng SGD (momentum kiểu PyTorch) trên đặc trưng cố định; ghi logit mọi mẫu sau mỗi epoch.
    n_out = 1: sigmoid (trả về (E, N)); n_out > 1: softmax (trả về (E, N, K)). `groups`: lấy mẫu cân bằng theo nhóm;
    None: xáo đều. Mỗi epoch ⌈N / batch⌉ bước."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(labels)
    n, d = x.shape
    rng = np.random.default_rng(seed)
    w = np.zeros((d, n_out))
    b = np.zeros(n_out)
    vw, vb = np.zeros_like(w), np.zeros_like(b)
    steps = int(np.ceil(n / batch))
    if groups is not None:
        if batch % len(groups):
            raise ValueError("batch phải chia hết cho số nhóm")
        sampler = _group_sampler(groups, batch // len(groups), rng)
    hist = []
    for _ in range(epochs):
        perm = rng.permutation(n) if groups is None else None
        for s in range(steps):
            idx = perm[s * batch:(s + 1) * batch] if groups is None else next(sampler)
            z = x[idx] @ w + b
            if n_out == 1:
                g = 1.0 / (1.0 + np.exp(-z[:, 0])) - y[idx]
                g = g[:, None]
            else:
                z = z - z.max(axis=1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(axis=1, keepdims=True)
                p[np.arange(len(idx)), y[idx]] -= 1.0
                g = p
            g /= len(idx)
            gw = x[idx].T @ g + weight_decay * w
            gb = g.sum(axis=0)
            vw = momentum * vw + gw
            vb = momentum * vb + gb
            w -= lr * vw
            b -= lr * vb
        z_all = x @ w + b
        hist.append(z_all[:, 0] if n_out == 1 else z_all)
    return np.stack(hist)
