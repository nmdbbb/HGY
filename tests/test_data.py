import numpy as np
import pandas as pd
import pytest

from truyen_reco.data import preprocess
from truyen_reco.data.ingest import classify_role


def make_interactions(n_users=40, n_items=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for user in range(n_users):
        for item in rng.choice(n_items, size=rng.integers(6, 15), replace=False):
            rows.append({
                "user": f"u{user}", "media_id": int(item),
                "status": rng.choice(["COMPLETED", "CURRENT", "PLANNING",
                                      "DROPPED", "PAUSED"]),
                "score": rng.choice([np.nan, 80.0]),
                "progress": 10, "progress_volumes": 0, "repeat": 0,
                "started_at": None, "completed_at": None,
                "created_at": int(rng.integers(1_600_000_000, 1_700_000_000)),
                "updated_at": 1_700_000_000, "recruit_country": "KR",
            })
    return pd.DataFrame(rows)


def test_catchup_lifts_current_on_ongoing_series():
    """Đọc tới đầu sóng một bộ đang ra phải mạnh ngang đọc hết một bộ đã hoàn.

    Nếu không, mọi truyện đang ra bị dìm, và đang ra gần như trùng manhwa.
    """
    frame = pd.DataFrame([
        {"user": "a", "media_id": 1, "status": "CURRENT", "score": None,
         "progress": 200, "created_at": 1, "updated_at": 1},   # bắt kịp
        {"user": "b", "media_id": 1, "status": "CURRENT", "score": None,
         "progress": 4, "created_at": 1, "updated_at": 1},     # mới đọc
        {"user": "c", "media_id": 1, "status": "COMPLETED", "score": None,
         "progress": 200, "created_at": 1, "updated_at": 1},
    ])
    out = preprocess.label(frame).set_index("user")["confidence"]
    assert out["a"] > out["b"] * 2
    assert out["a"] == pytest.approx(out["c"], rel=0.05)


def test_catchup_falls_back_when_progress_missing():
    frame = pd.DataFrame([
        {"user": "a", "media_id": 9, "status": "CURRENT", "score": None,
         "progress": 0, "created_at": 1, "updated_at": 1},
    ])
    out = preprocess.label(frame)
    assert out["confidence"].iloc[0] == preprocess.CONFIDENCE["CURRENT"]


def test_frontier_ignores_hand_typed_outlier():
    """Một người nhập 'chương 9999' không được kéo lệch thang của cả truyện."""
    frame = pd.DataFrame([
        {"user": f"u{i}", "media_id": 1, "status": "CURRENT", "score": None,
         "progress": 100, "created_at": 1, "updated_at": 1} for i in range(20)
    ] + [{"user": "bad", "media_id": 1, "status": "CURRENT", "score": None,
          "progress": 9999, "created_at": 1, "updated_at": 1}])
    frontier = preprocess.chapter_frontier(frame)
    assert frontier[1] < 500


@pytest.mark.parametrize("role,expected", [
    ("Art (chs 1-179)", ("art",)),
    ("Story (chs 93-201)", ("story",)),
    ("Story & Art", ("story", "art")),
    ("Original Story", ("story",)),
    ("Translator (Polish)", ()),
    ("Lettering (English)", ()),
    ("", ()),
    (None, ()),
])
def test_classify_role(role, expected):
    assert classify_role(role) == expected


def test_planning_is_not_a_positive_signal():
    frame = make_interactions()
    labelled = preprocess.label(frame)
    planning = labelled[labelled["status"] == "PLANNING"]
    assert (planning["signal"] == "wishlist").all()
    assert "positive" not in set(planning["signal"])


def test_dropped_is_negative_not_positive():
    labelled = preprocess.label(make_interactions())
    dropped = labelled[labelled["status"] == "DROPPED"]
    assert (dropped["signal"] == "negative").all()


def test_core_filter_enforces_minimums():
    frame = preprocess.label(make_interactions())
    positives = frame[frame["signal"].isin({"positive", "weak"})]
    core = preprocess.filter_core(positives, min_user=4, min_item=4)
    assert core["user"].value_counts().min() >= 4
    assert core["media_id"].value_counts().min() >= 4


def test_temporal_split_has_no_future_leak():
    frame = preprocess.label(make_interactions())
    train, test, cutoff = preprocess.temporal_split(frame, test_fraction=0.2)
    assert train["event_time"].max() <= cutoff
    assert test["event_time"].min() > cutoff


def test_holdout_users_are_fully_removed_from_train():
    frame = preprocess.label(make_interactions())
    kept, held = preprocess.holdout_users(frame, fraction=0.2, min_items=3)
    assert len(held) > 0
    assert set(kept["user"]) & set(held["user"]) == set()


def test_cold_users_never_appear_in_train():
    result = preprocess.run(make_interactions(n_users=60), min_user=3, min_item=3)
    cold = set(result["cold_users"]["user"])
    assert cold
    assert cold & set(result["train"]["user"]) == set()


def test_dedupe_merges_repeats_keeps_latest_and_drops_hoarders():
    from truyen_reco.data.ingest import dedupe

    rows = [
        {"user": "a", "media_id": 1, "progress": 10, "updated_at": 1},
        {"user": "a", "media_id": 1, "progress": 20, "updated_at": 2},
        {"user": "a", "media_id": 2, "progress": 5, "updated_at": 1},
    ] + [{"user": "bot", "media_id": i, "progress": 1, "updated_at": 1}
         for i in range(50)]
    out = dedupe(pd.DataFrame(rows), max_items_per_user=10)
    assert set(out["user"]) == {"a"}
    assert len(out) == 2
    assert out[out["media_id"] == 1]["progress"].iloc[0] == 20


def _pace_fixture():
    media = pd.DataFrame({
        "media_id": [1, 2, 3], "chapters": [100.0, 50.0, 20.0],
        "volumes": [10.0, 5.0, 2.0], "start_year": [2010.0, 2015.0, 2020.0],
        "end_year": [2018.0, np.nan, 2021.0],
        "pub_status": ["FINISHED", "RELEASING", "FINISHED"],
        "popularity": [9, 1_000_000, 5],
    })
    train = pd.DataFrame([
        {"user": u, "media_id": m, "status": "COMPLETED", "score": 80.0,
         "progress": 10, "updated_at": 100}
        for u in ("a", "b", "c") for m in (1, 2) if not (u == "c" and m == 2)
    ])
    return media, train


def _drop(user, media_id, updated_at, progress=10):
    return {"user": user, "media_id": media_id, "status": "DROPPED",
            "score": np.nan, "progress": progress, "updated_at": updated_at}


def test_dropped_rows_are_cut_by_update_time_and_scope():
    from truyen_reco.features.build_features import dropped_before_cutoff

    media, train = _pace_fixture()
    cutoff = pd.Timestamp(1_000, unit="s")
    interactions = pd.DataFrame([
        _drop("c", 2, 900),                # hợp lệ
        _drop("a", 3, 1_000),              # đúng mốc: hợp lệ
        _drop("b", 3, 1_001),              # bỏ SAU mốc cắt
        _drop("c", 3, 0),                  # không rõ thời điểm
        _drop("ngoài", 1, 500),            # người không có trong train
        _drop("a", 99, 500),               # truyện ngoài lõi
        _drop("a", 1, 500),                # cặp đã là mẫu dương trong train
    ])
    out = dropped_before_cutoff(interactions, train, media, cutoff)
    assert sorted(zip(out["user"], out["media_id"])) == [("a", 3), ("c", 2)]


def test_pace_uses_dropped_rows_and_train_counts():
    from truyen_reco.features.build_features import build_pace

    media, train = _pace_fixture()
    dropped = pd.DataFrame([_drop("c", 2, 900, progress=5)])
    _, before = build_pace(media, train)
    vectors, after = build_pace(media, train, dropped=dropped)

    assert before["drop_rate"].nunique() == 1          # lỗi L1
    assert after["drop_rate"].nunique() > 1
    assert after.set_index("media_id").loc[2, "mean_drop_position"] == pytest.approx(0.1)
    # Lỗi L2: độ phổ biến đếm trong train, không lấy `popularity` lúc crawl,
    # và dòng bỏ dở không được tính là lượt đọc dương.
    np.testing.assert_allclose(after["log_popularity"], np.log1p([3, 2, 0]))
    assert vectors.shape == (3, 13)


def test_rebuild_pace_keeps_every_other_array(tmp_path):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from rebuild_pace import rebuild

    media, train = _pace_fixture()
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    media.to_parquet(src / "media_core.parquet")
    train.to_parquet(src / "train.parquet")
    pd.DataFrame([_drop("c", 2, 900)]).to_parquet(src / "interactions.parquet")
    (src / "index.json").write_text(json.dumps({
        "item_index": {"1": 0, "2": 1, "3": 2}, "user_index": {},
        "cutoff": str(pd.Timestamp(1_000, unit="s")),
    }), encoding="utf-8")
    arrays = {"facet_pace": np.zeros((3, 13)), "facet_theme": np.ones((3, 4)),
              "user_factors": np.ones((2, 2)), "item_factors": np.ones((3, 2)),
              "popularity": np.arange(3.0), "art_raw": np.ones((1, 15)),
              "art_ids": np.array([1])}
    np.savez_compressed(src / "facets.npz", **arrays)
    original = (src / "facets.npz").read_bytes()

    report = rebuild(src, out)

    assert report["dropped_rows_added"] == 1
    assert (src / "facets.npz").read_bytes() == original   # nguồn chỉ đọc
    with np.load(out / "facets.npz") as blob:
        assert set(blob.files) == set(arrays)
        for key in set(arrays) - {"facet_pace"}:
            np.testing.assert_array_equal(blob[key], arrays[key])
        assert np.abs(blob["facet_pace"]).sum() > 0
    with pytest.raises(ValueError):
        rebuild(src, src)
