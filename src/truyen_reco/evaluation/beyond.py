"""Chỉ số bổ sung cho NDCG@10: lệch phổ biến, bất ngờ, dồn lượt hiển thị.

Tài liệu: Steck 2011 (recall phân tầng theo độ phổ biến), Ge và cộng sự 2010
(serendipity = vừa bất ngờ so với bộ gợi ý tầm thường, vừa đúng).
"""

import numpy as np


def stratified_recall(recommended, relevant, counts, k, beta=0.5):
    """Recall mà đáp án hiếm nặng ký hơn: trọng số mỗi đáp án là count^-beta.

    beta = 0 trở về Recall@k thường. `counts` là số lượt đọc trong train (Steck
    định nghĩa trên số quan sát đúng; dùng train để trọng số không phụ thuộc
    tập kiểm tra). Mục chưa có lượt nào tính như có một lượt.
    """
    if not relevant:
        return np.nan
    weight = {i: max(counts.get(i, 0), 1) ** -beta for i in relevant}
    hit = sum(weight[i] for i in set(recommended[:k]) & relevant)
    return hit / sum(weight.values())


def serendipity(recommended, relevant, expected, k):
    """Tỉ lệ chỗ trong top-k vừa đúng vừa KHÔNG nằm trong danh sách dễ đoán."""
    top = recommended[:k]
    if not top:
        return 0.0
    return len((set(top) & relevant) - set(expected)) / k


def gini(exposure):
    """Gini của số lần mỗi mục được hiển thị, tính trên TOÀN danh mục.

    0 = mọi mục được hiển thị bằng nhau; gần 1 = dồn vào rất ít mục.
    """
    values = np.sort(np.asarray(exposure, dtype=np.float64))
    n, total = len(values), values.sum()
    if not n or total <= 0:
        return np.nan
    rank = np.arange(1, n + 1)
    return float(((2 * rank - n - 1) * values).sum() / (n * total))


def share_in(recommended, flagged, k):
    """Tỉ lệ chỗ trong top-k rơi vào tập `flagged` (đã bỏ dở, định đọc...)."""
    top = recommended[:k]
    return len(set(top) & set(flagged)) / k if top else 0.0
