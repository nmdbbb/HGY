import pytest
from fastapi.testclient import TestClient

from truyen_reco.api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("body", [
    {"picked_ids": [1], "top_k": 0},
    {"picked_ids": [1], "top_k": 51},
    {"picked_ids": list(range(101))},
    {"user_id": "x" * 65},
    {"picked_ids": [1], "countries": ["US"]},
])
def test_recommend_rejects_out_of_range_input(body):
    assert client.post("/recommend", json=body).status_code == 422


@pytest.mark.parametrize("n", [0, 49, 100000])
def test_onboarding_limits_grid_size(n):
    assert client.get("/onboarding", params={"n": n}).status_code == 422
