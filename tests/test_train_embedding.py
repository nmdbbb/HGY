"""Các lỗi huấn luyện đã sửa: tên tệp trọng số (B1) và hiệu chỉnh logQ (M1)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from truyen_reco.models.two_tower import TEMPERATURE, training_logits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_embedding import TIME_COLUMNS, blob_path, time_features, train_model


# ---- B1: hai mục tiêu không ghi đè trọng số của nhau --------------------
def test_taste_split_never_writes_over_the_temporal_weights():
    temporal = blob_path(Path("d"), "feed", "temporal")
    taste = blob_path(Path("d"), "feed", "taste")
    # temporal giữ tên cũ: API và eval_saved.py đang đọc đúng tên đó
    assert temporal == Path("d/two_tower_feed.pt")
    assert taste == Path("d/two_tower_feed_taste.pt")


# ---- M1: logQ trừ SAU khi chia nhiệt độ ---------------------------------
def batch():
    positive = torch.tensor([[0.5], [0.2]])
    negative = torch.tensor([[0.1, -0.3, 0.4], [0.0, 0.6, -0.1]])
    log_q = torch.tensor([-2.0, -7.0, -10.0])
    return positive, negative, log_q


def test_log_q_is_not_scaled_by_the_temperature():
    """`s/T − log q` trên cột âm. Bản lỗi tính `(s − log q)/T`, mạnh gấp ~14 lần."""
    positive, negative, log_q = batch()
    logits = training_logits(positive, negative, correction=log_q)

    assert torch.allclose(logits[:, :1], positive / TEMPERATURE)
    assert torch.allclose(logits[:, 1:], negative / TEMPERATURE - log_q)
    assert not torch.allclose(logits[:, 1:], (negative - log_q) / TEMPERATURE)


def test_popularity_bias_is_inside_the_temperature():
    positive, negative, _ = batch()
    pos_bias = torch.tensor([[0.3], [-0.2]])
    neg_bias = torch.tensor([[0.1, 0.2, 0.3]])
    gate = torch.tensor([[1.5], [0.5]])
    logits = training_logits(positive, negative, pos_bias, neg_bias, gate)

    assert torch.allclose(logits[:, :1], (positive + gate * pos_bias) / TEMPERATURE)
    assert torch.allclose(logits[:, 1:], (negative + gate * neg_bias) / TEMPERATURE)


def test_log_q_also_corrects_the_positive_column():
    """Yi 2019: mẫu dương cũng phải trừ log q, nếu không truyện hiếm bị đẩy điểm."""
    positive, negative, log_q = batch()
    positive_log_q = torch.tensor([[-2.0], [-9.0]])
    logits = training_logits(positive, negative, correction=log_q,
                             positive_correction=positive_log_q)
    assert torch.allclose(logits[:, :1], positive / TEMPERATURE - positive_log_q)


def test_false_negatives_stay_blocked_after_correction():
    positive, negative, log_q = batch()
    blocked = torch.tensor([[True, False, False], [False, False, True]])
    logits = training_logits(positive, negative, correction=log_q,
                             blocked=blocked)
    assert (logits[:, 1:][blocked] <= -1e4).all()
    assert (logits[:, 1:][~blocked] > -1e3).all()


def test_training_loop_runs_with_every_term_switched_on():
    """Chạy thật một epoch nhỏ, để chắc vòng lặp nối đúng với hàm logits."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "user": np.repeat([f"u{i}" for i in range(6)], 5),
        "media_id": np.concatenate(
            [rng.choice(12, 5, replace=False) for _ in range(6)]),
        "event_time": pd.date_range("2024-01-01", periods=30, tz="UTC"),
        "confidence": 1.0,
    })
    item_index = {i: i for i in range(12)}
    content = rng.standard_normal((12, 4)).astype(np.float32)
    times = rng.standard_normal((12, 2)).astype(np.float32)
    counts = np.bincount(frame["media_id"], minlength=12)
    losses = []

    state = train_model(
        frame, item_index, content, times,
        pd.Timestamp("2024-03-01", tz="UTC"), counts, dim=8, epochs=1,
        batch_size=8, n_negatives=4, use_time=True, trend_gate=True,
        use_logq=True, log=losses.append)

    assert len(losses) == 1
    assert all(torch.isfinite(p).all() for p in state["model"].parameters())


# ---- L3: nhánh taste không được đếm lượt sau mốc cắt vào "60 ngày gần" ---
def test_recent_popularity_ignores_events_after_the_cutoff():
    cutoff = pd.Timestamp("2024-03-01", tz="UTC")
    media = pd.DataFrame({"media_id": [0, 1], "pub_status": ["FINISHED"] * 2,
                          "start_year": [2020, 2020]})
    train = pd.DataFrame({
        "media_id": [0, 1],
        "event_time": [cutoff - pd.Timedelta(days=5),
                       cutoff + pd.Timedelta(days=5)],
    })
    table, counts = time_features(media, train, {0: 0, 1: 1}, cutoff)
    recent = table[:, TIME_COLUMNS.index("log_pop_60d")]

    assert counts.tolist() == [1, 1]       # tổng lượt vẫn là của cả train
    assert recent[0] > recent[1]
