"""Xếp truyện chưa có lượt đọc: hồi quy từ nội dung sang không gian ALS.

Chỉ dùng chủ đề và người sáng tác. KHÔNG dùng bìa: trên AniList bìa chỉ được
tải cho truyện phổ biến lúc thu thập, nên việc có bìa đã mang thông tin tương lai.
"""

import numpy as np


class ContentToALS:
    def __init__(self, content, item_factors, known, lam=10.0):
        """content: [n truyện × d]; known: mặt nạ truyện có trong train."""
        design = np.hstack([content, np.ones((len(content), 1))])
        x, y = design[known], item_factors[known]
        weights = np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)
        self.predicted = (design @ weights).astype(np.float32)
        self.new = ~np.asarray(known)

    def scores(self, user_vector):
        return self.predicted @ user_vector
