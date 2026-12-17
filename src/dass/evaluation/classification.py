"""Metric phân loại nhị phân ở ngưỡng CỐ ĐỊNH (mặc định 0.5 — không dò trên val / test)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

# thứ tự cột trong bảng báo cáo
KEY_METRICS = ["roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "balanced_accuracy", "g_mean", "mcc",
               "macro_f1", "precision", "accuracy"]
METRIC_LABELS = {"roc_auc": "AUC", "pr_auc": "PR-AUC", "f1": "F1", "sensitivity": "Sens.", "specificity": "Spec.",
                 "balanced_accuracy": "BA", "g_mean": "G-mean", "mcc": "MCC", "macro_f1": "Macro-F1",
                 "precision": "Prec.", "accuracy": "Acc."}


def max_mcc_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Ngưỡng t* tối đa MCC trên VAL (khoá trước test). Ứng viên = các giá trị xác suất phân biệt (dự đoán dương khi
    p ≥ t). Hoà MCC -> sensitivity cao hơn -> ngưỡng lớn hơn (quy tắc cố định, so sánh bộ (MCC, sens, t)).
    Val chỉ một lớp: MCC = 0 với mọi t nên quyết định bởi sens -> toàn dương: t = min(p); toàn âm: t = max(p).
    Val rỗng -> 0.5."""
    y = np.asarray(y_val).astype(int)
    p = np.asarray(p_val, dtype=np.float64)
    best: tuple[float, float, float] | None = None
    for t in np.unique(p):
        pred = (p >= t).astype(int)
        key = (float(matthews_corrcoef(y, pred)), float(recall_score(y, pred, zero_division=0)), float(t))
        if best is None or key > best:
            best = key
    return 0.5 if best is None else best[2]


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    """Metric ngưỡng-độc-lập (ROC-AUC, PR-AUC) + metric tại ngưỡng `thr`. Lớp dương = chỉ số 1."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = recall_score(y_true, y_pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    both_classes = len(np.unique(y_true)) == 2
    return {"roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
            "pr_auc": float(average_precision_score(y_true, y_prob)) if both_classes else float("nan"),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "g_mean": float(np.sqrt(sensitivity * specificity)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "mcc": float(matthews_corrcoef(y_true, y_pred))}


# metric phụ thuộc ngưỡng báo cáo song song ở hai ngưỡng (AP/AUC không phụ thuộc ngưỡng nên không lặp lại)
THRESHOLD_METRICS = ("sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "mcc")


def metrics_at_two_thresholds(y_val: np.ndarray, p_val: np.ndarray, y_test: np.ndarray,
                                p_test: np.ndarray, fixed: float = 0.5) -> dict[str, float]:
    """Metric TEST tại (a) ngưỡng cố định `fixed` (hậu tố `_t05`) và (b) ngưỡng tối đa MCC chọn CHỈ trên val
    (`max_mcc_threshold(y_val, p_val)`, hậu tố `_valmcc`), áp nguyên vào test. y_test/p_test không bao giờ được
    dùng để chọn ngưỡng. Trả thêm `thr_valmcc` (ngưỡng đã chọn)."""
    thr = max_mcc_threshold(y_val, p_val)
    out: dict[str, float] = {"thr_valmcc": float(thr)}
    for suffix, t in (("t05", fixed), ("valmcc", thr)):
        m = binary_metrics(y_test, p_test, t)
        out |= {f"{k}_{suffix}": m[k] for k in THRESHOLD_METRICS}
    return out


def sens_at_spec(y: np.ndarray, p: np.ndarray, spec: float) -> float:
    """Sensitivity lớn nhất trên đường ROC (của chính tập được truyền vào) với specificity ≥ `spec`.

    Không phụ thuộc ngưỡng: điểm vận hành đọc từ ROC của tập test, KHÔNG khoá từ val. So sánh bằng SỐ ĐẾM FP
    (fp ≤ ⌊(1 − spec)·n_neg⌋) để tránh sai số dấu phẩy động: 1 − 0,9 = 0,0999… làm mất điểm FPR đúng bằng 0,1.
    """
    from sklearn.metrics import roc_curve
    y = np.asarray(y).astype(int)
    n_neg = int((y == 0).sum())
    fpr, tpr, _ = roc_curve(y, p)
    fp = np.rint(fpr * n_neg)
    allowed = np.floor((1.0 - spec) * n_neg + 1e-9)
    return float(tpr[fp <= allowed].max())
