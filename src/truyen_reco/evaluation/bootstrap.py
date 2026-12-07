"""Bootstrap ghép cặp theo người dùng và hiệu chỉnh Holm.

Kiểm định theo seed chỉ đo nhiễu khởi tạo. Câu hỏi "đổi tập người đọc thì chênh
lệch còn không" phải lấy mẫu lại **người**, và lấy cùng một người cho cả hai mô
hình (ghép cặp) để phần dễ/khó của từng người triệt tiêu.
"""

import numpy as np


def paired_bootstrap(a, b, n_resamples=10_000, seed=0, level=0.95,
                     chunk=200):
    """Hiệu trung bình `a - b` theo người, KTC phân vị và p hai phía.

    `a[i]` và `b[i]` phải là cùng một người đọc.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("hai vector phải cùng độ dài, mỗi phần tử một người")
    difference = a - b
    if not np.isfinite(difference).all():
        raise ValueError("có giá trị không hữu hạn")
    n = len(difference)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        picks = rng.integers(0, n, size=(size, n))
        means[start:start + size] = difference[picks].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    # +1 ở tử và mẫu: p của bootstrap không bao giờ được bằng đúng 0.
    below = (np.sum(means <= 0) + 1) / (n_resamples + 1)
    above = (np.sum(means >= 0) + 1) / (n_resamples + 1)
    return {
        "n_users": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(difference.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p": float(min(1.0, 2 * min(below, above))),
    }


def holm(p_values):
    """p đã hiệu chỉnh Holm-Bonferroni, giữ nguyên thứ tự đầu vào."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    scaled = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted.tolist()


def verdict(row, alpha=0.05):
    """Luật đọc đã chốt: chỉ nói "hơn"/"kém" khi qua Holm."""
    if row["p_holm"] >= alpha or row["diff"] == 0:
        return "chưa khác biệt"
    return "hơn" if row["diff"] > 0 else "kém"
