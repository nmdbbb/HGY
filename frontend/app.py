"""Demo: chọn vài ảnh bìa (hoặc một người đọc mẫu), nhận gợi ý kèm lý do.

    streamlit run frontend/app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from truyen_reco.api.service import RecommenderService  # noqa: E402

COUNTRY_LABEL = {"JP": "Manga", "KR": "Manhwa", "CN": "Manhua"}
FACET_LABEL = {"art": "nét vẽ", "pace": "nhịp truyện",
               "theme": "chủ đề", "creator": "người sáng tác"}


@st.cache_resource
def load_service():
    return RecommenderService()


st.set_page_config(page_title="Gợi ý truyện tranh", layout="wide")
st.title("Gợi ý truyện tranh")
st.caption("Manga · Manhwa · Manhua — gợi ý kèm điểm giống về nét vẽ, nhịp "
           "truyện, chủ đề và người sáng tác")

try:
    service = load_service()
except FileNotFoundError:
    st.error("Chưa có artifact trong thư mục dữ liệu (mặc định data/processed).")
    st.stop()

if "picked" not in st.session_state:
    st.session_state.picked = []

with st.sidebar:
    st.header("Tuỳ chọn")
    mode = st.radio("Bạn là ai?", options=["new", "sample"],
                    format_func=lambda v: {"new": "Người đọc mới (chọn bìa)",
                                           "sample": "Người đọc mẫu có lịch sử"}[v])
    wanted = st.multiselect(
        "Loại truyện", options=list(COUNTRY_LABEL),
        format_func=lambda c: COUNTRY_LABEL[c], default=list(COUNTRY_LABEL))
    top_k = st.slider("Số gợi ý", 5, 30, 10)
    discovery = st.slider(
        "Ưu tiên truyện ít người biết", 0.0, 0.8, 0.0, 0.1,
        help="0 là chính xác nhất. Ở 0,2 phép đo offline cho tỉ lệ người có "
             "gợi ý trúng gần như giữ nguyên, truyện ít người biết tăng từ "
             "12% lên 21%. Kéo cao hơn thì độ chính xác giảm rõ.")
    engine = st.radio(
        "Kiểu gợi ý",
        options=["auto", "feed", "discover", "gated", "hybrid"]
        if service.towers else ["auto", "hybrid"],
        format_func=lambda v: {
            "auto": "Mặc định",
            "feed": "So sánh · hai tháp: truyện đang được đọc",
            "discover": "So sánh · hai tháp: khám phá",
            "gated": "So sánh · hai tháp: theo gu phổ biến của bạn",
            "hybrid": "So sánh · ALS + nội dung"}[v])
    if engine == "auto":
        st.caption({"rerank": "Mặc định: gom ứng viên từ nhiều nguồn rồi học "
                              "cách xếp hạng.",
                    "hybrid": "Mặc định: hệ hai tầng (ALS + nội dung).",
                    "routed": "Mặc định: mô hình hai tháp."}[service.auto_engine])
    if st.button("Chọn lại từ đầu"):
        st.session_state.picked = []
        st.rerun()
    st.caption("Truyện gắn nhãn 18+ đã được lọc. Dữ liệu và ảnh bìa lấy từ "
               "AniList; bản quyền ảnh bìa thuộc tác giả và nhà phát hành. "
               "Đồ án học tập, phi thương mại.")


def show_cards(cards, per_row=6):
    columns = st.columns(per_row)
    for position, card in enumerate(cards):
        with columns[position % per_row]:
            if card["cover_url"]:
                st.image(card["cover_url"], width="stretch")
            st.caption(f"{card['title'][:40]} · "
                       f"{COUNTRY_LABEL.get(card['country'], '?')}")


user_id, picked = None, []
if mode == "sample":
    samples = service.sample_users()
    if not samples:
        st.info("Không có người đọc mẫu trong dữ liệu.")
        st.stop()
    # Chỉ hiện số thứ tự, không hiện mã: demo có thể được quay lại
    chosen_user = st.selectbox(
        "Chọn người đọc mẫu", range(len(samples)),
        format_func=lambda i: f"Người đọc mẫu {i + 1} "
                              f"({len(service.history[samples[i]])} truyện đã đọc)")
    user_id = samples[chosen_user]
    st.subheader("1. Một phần truyện người này đã đọc")
    show_cards(service.history_cards(user_id, n=6))
else:
    st.subheader("1. Chọn vài bìa truyện bạn thấy hợp mắt")
    st.caption("Lưới này trải đều các cụm nét vẽ khác nhau, không cần lịch sử đọc.")

    columns = st.columns(6)
    for position, card in enumerate(service.onboarding(n_options=12)):
        with columns[position % 6]:
            if card["cover_url"]:
                st.image(card["cover_url"], width="stretch")
            label = COUNTRY_LABEL.get(card["country"], "?")
            chosen = card["media_id"] in st.session_state.picked
            if st.button(("✓ " if chosen else "") + f"{card['title'][:28]}",
                         key=f"pick-{card['media_id']}", width="stretch"):
                if chosen:
                    st.session_state.picked.remove(card["media_id"])
                else:
                    st.session_state.picked.append(card["media_id"])
                st.rerun()
            st.caption(label)

    if not st.session_state.picked:
        st.info("Chọn ít nhất một truyện để nhận gợi ý.")
        st.stop()
    picked = st.session_state.picked

st.divider()
st.subheader("2. Gợi ý cho bạn")

result = service.recommend(user_id=user_id, picked_ids=picked, top_k=top_k,
                           countries=wanted or None, engine=engine,
                           discovery=discovery)

if result["engine"] != engine and engine != "auto":
    st.warning(f"Chưa có trọng số hai tháp cho **{engine}** — đang dùng "
               f"`{result['engine']}`.")

weights = result["facet_weights"]
if result["engine"] == "rerank":
    st.caption("Mỗi lý do nêu truyện bạn đã đọc hoặc chọn có nhiều người đọc "
               "chung nhất với truyện được gợi: một trong nhiều tín hiệu mô "
               "hình dùng, không phải toàn bộ phép tính.")
elif weights:
    ranked = sorted(weights.items(), key=lambda kv: -kv[1])
    st.caption("Trọng số mặt của hệ hai tầng: "
               + " · ".join(f"{FACET_LABEL.get(k, k)} {v:.2f}" for k, v in ranked))
else:
    st.caption("Lý do dưới mỗi truyện là so khớp nội dung sau khi mô hình đã "
               "chọn, không phải cách mô hình tính điểm.")

if not result["items"]:
    st.info("Không còn truyện nào khớp bộ lọc.")

fresh = service.recommend_new(user_id=user_id, picked_ids=picked, top_k=6,
                              countries=wanted or None)
main_list, new_lane = st.tabs(["Dành cho bạn", "Truyện mới, chưa ai đọc"])
with new_lane:
    if fresh:
        st.caption("Những truyện chưa có lượt đọc nào trong dữ liệu huấn luyện, "
                   "xếp theo nội dung (chủ đề, người sáng tác). Kém chính xác "
                   "hơn danh sách chính, nhưng là đường duy nhất để truyện mới "
                   "được nhìn thấy.")
        columns = st.columns(6)
        for position, card in enumerate(fresh):
            with columns[position % 6]:
                if card["cover_url"]:
                    st.image(card["cover_url"], width="stretch")
                st.markdown(f"**{card['title'][:40]}**")
                st.caption(card["reason"])
    else:
        st.info("Chưa có làn truyện mới cho lựa chọn này.")

with main_list:
    for card in result["items"]:
        left, right = st.columns([1, 5])
        with left:
            if card["cover_url"]:
                st.image(card["cover_url"], width="stretch")
        with right:
            st.markdown(f"**{card['title']}**  ·  {COUNTRY_LABEL.get(card['country'], '')}")
            st.write(card["reason"])
            if card["breakdown"]:
                st.caption("Độ giống nội dung: " + card["breakdown"])
        st.divider()
