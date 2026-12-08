"""Học lại ALS đúng trên tập train đang được chấm (L3).

Nhánh `taste` chia lại dữ liệu, nên vector ALS đã lưu (học trên train cắt theo
thời gian) đã thấy phần lớn mục test của nhánh đó và không thấy truyện chỉ xuất
hiện sau mốc cắt. So với nó không phải so cùng dữ liệu.
"""

from truyen_reco.models.collaborative import ALS, build_matrix


def fit_als(train, item_index, factors=64, iterations=15):
    """Cùng cách dựng và tham số với `scripts/train.py`.

    Trả về `(user_factors, item_factors, user_index)`.
    """
    user_index = {user: i for i, user in enumerate(sorted(train["user"].unique()))}
    model = ALS(factors=factors, iterations=iterations).fit(
        build_matrix(train, user_index, item_index))
    return model.user_factors, model.item_factors, user_index
