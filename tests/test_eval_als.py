import pandas as pd

from truyen_reco.evaluation.als_refit import fit_als


def test_fit_als_only_sees_the_given_train():
    item_index = {1: 0, 2: 1, 3: 2}
    train = pd.DataFrame({"user": ["b", "a", "a"], "media_id": [1, 1, 2],
                          "confidence": [1.0, 2.0, 1.0]})
    users, items, user_index = fit_als(train, item_index, factors=4,
                                       iterations=3)
    assert user_index == {"a": 0, "b": 1}
    assert users.shape == (2, 4) and items.shape == (3, 4)
    # Truyện không có trong train thì không được có vector.
    assert not items[2].any()
