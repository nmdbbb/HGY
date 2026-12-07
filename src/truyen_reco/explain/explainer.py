"""Sinh lý do cho từng gợi ý.

Đây là giải thích HẬU KIỂM: sau khi mô hình đã chọn truyện, ta so truyện đó với
những gì người đọc đã chọn trên từng mặt nội dung và nêu mặt giống nổi nhất. Câu
chữ chỉ được nói "giống ở đâu", không được nói mô hình chọn VÌ mặt đó — hai tháp
không chấm điểm theo từng mặt.
"""

import numpy as np

FACET_LABEL = {
    "art": "nét vẽ",
    "pace": "nhịp truyện",
    "theme": "chủ đề",
    "creator": "người sáng tác",
}


def describe_art(raw_row, names):
    """Dịch thống kê nét vẽ thành chữ người đọc hiểu được."""
    values = dict(zip(names, raw_row))
    parts = []
    if values.get("stroke_mean", 0) > 2.2:
        parts.append("nét dày")
    elif values.get("stroke_mean", 0) < 1.4:
        parts.append("nét mảnh")
    if values.get("screentone_energy", 0) > 0.32:
        parts.append("nhiều screentone")
    if values.get("saturation_mean", 0) > 0.45:
        parts.append("màu rực")
    elif values.get("saturation_mean", 0) < 0.15:
        parts.append("gần như đen trắng")
    if values.get("ink_ratio", 0) > 0.3:
        parts.append("mảng tối lớn")
    return ", ".join(parts)


def describe_pace(media_row):
    parts = []
    chapters = media_row.get("chapters")
    if chapters and chapters == chapters:
        if chapters >= 200:
            parts.append(f"bộ dài {int(chapters)} chương")
        elif chapters <= 60:
            parts.append(f"bộ ngắn {int(chapters)} chương")
        else:
            parts.append(f"{int(chapters)} chương")
    parts.append("đã hoàn" if media_row.get("pub_status") == "FINISHED" else "đang ra")
    return ", ".join(parts)


class Explainer:
    def __init__(self, facet_model, media, index, art_raw=None, art_ids=None,
                 art_names=None):
        self.facets = facet_model
        self.index = index
        self.reverse = {v: k for k, v in index.items()}
        self.media = media.set_index("media_id")
        self.art_names = art_names or []
        self.art_lookup = {}
        if art_raw is not None and art_ids is not None:
            self.art_lookup = {int(i): art_raw[n] for n, i in enumerate(art_ids)}

    def _title(self, media_id):
        if media_id in self.media.index:
            title = self.media.loc[media_id, "title"]
            if isinstance(title, str):
                return title
        return f"#{media_id}"

    def _nearest_in_history(self, facet, item_position, history_positions):
        vectors = self.facets.facets.get(facet)
        if vectors is None or not history_positions:
            return None
        usable = [p for p in history_positions if self.facets.available[facet][p]]
        if not usable or not self.facets.available[facet][item_position]:
            return None
        scores = vectors[usable] @ vectors[item_position]
        return usable[int(np.argmax(scores))]

    def explain(self, media_id, history_ids, facet_scores, weights,
                verb="đã chọn"):
        """facet_scores: {mặt: điểm cosine của chính truyện này}.

        `weights` chỉ dùng để chọn mặt đem ra nói.
        """
        item_position = self.index.get(media_id)
        row = self.media.loc[media_id] if media_id in self.media.index else {}
        similar = {
            name: weights.get(name, 0.0) * value
            for name, value in facet_scores.items()
            if value is not None and np.isfinite(value) and value > 0
        }
        if item_position is None or not similar:
            return (f"Chưa tìm được điểm giống rõ với những gì bạn {verb} "
                    f"({describe_pace(row)}).")

        facet = max(similar, key=similar.get)
        history_positions = [self.index[m] for m in history_ids if m in self.index]
        anchor = self._nearest_in_history(facet, item_position, history_positions)
        anchor_title = self._title(self.reverse[anchor]) if anchor is not None else None
        lead = f"Giống những gì bạn {verb} ở {FACET_LABEL.get(facet, facet)}"
        near = f"gần với {anchor_title}" if anchor_title else ""

        detail = ""
        if facet == "creator" and anchor is not None:
            # Gần nhau trong không gian SVD chưa chắc là chung người
            if self._shares_staff(media_id, self.reverse[anchor]):
                near = f"chung người sáng tác với {anchor_title}"
        elif facet == "art":
            detail = describe_art(self.art_lookup.get(media_id, []), self.art_names)
        elif facet == "pace":
            detail = describe_pace(row)
        elif facet == "theme" and anchor is not None:
            anchor_id = self.reverse[anchor]
            if anchor_id in self.media.index and media_id in self.media.index:
                shared = sorted(set(self.media.loc[media_id, "tag_names"][:12])
                                & set(self.media.loc[anchor_id, "tag_names"][:12]))
                detail = ", ".join(shared[:3])

        text = f"{lead}: {near}" if near else lead
        return f"{text} ({detail})." if detail else f"{text}."

    def _shares_staff(self, left, right):
        def staff(media_id):
            if media_id not in self.media.index:
                return set()
            row = self.media.loc[media_id]
            return {i for field in ("staff_story_ids", "staff_art_ids")
                    if field in row for i in row[field]}
        return bool(staff(left) & staff(right))

    def facet_breakdown(self, facet_scores, weights):
        """Dòng phụ cho giao diện: độ giống cosine từng mặt, đổi ra phần trăm."""
        parts = []
        for name, value in facet_scores.items():
            if value is None or not np.isfinite(value) or weights.get(name, 0) <= 0:
                continue
            parts.append(f"{FACET_LABEL.get(name, name)} {max(0.0, value) * 100:.0f}%")
        return " · ".join(parts)
