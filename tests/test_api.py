"""API tests against the real trained model. Run from the project folder:  pytest -q tests/"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

MODEL = Path(__file__).resolve().parent.parent / "models" / "price_v1_full.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="download the model: gh release download v1-model -D models")

PHONE = "Electronics/Cell Phones & Accessories/Cell Phones & Smartphones"


@pytest.fixture(scope="module")
def client():
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_categories_filter(client):
    cats = client.get("/categories", params={"q": "smartphones"}).json()
    assert PHONE in cats
    assert all("smartphones" in c.lower() for c in cats)


def test_price_basic(client):
    r = client.post("/price", json={"title": "iPhone 11 64GB unlocked", "brand": "apple", "category": PHONE,
                                    "description": "works great, small scratch on back", "condition": 3})
    assert r.status_code == 200
    b = r.json()
    assert 20 < b["price"] < 2000
    assert b["low"] <= b["price"] <= b["high"]
    assert b["brand_used"] == "Apple" and b["brand_recognized"]  # case-insensitive brand match
    assert b["category_recognized"]


def test_newer_and_bigger_costs_more(client):
    def p(title):
        return client.post("/price", json={"title": title, "brand": "Apple", "category": PHONE, "condition": 2}).json()["price"]
    assert p("iPhone 13 Pro Max 256GB unlocked") > p("iPhone 7 32GB")


def test_case_is_flagged_and_cheap(client):
    phone = client.post("/price", json={"title": "iPhone 12 128GB", "brand": "Apple", "category": PHONE}).json()
    case = client.post("/price", json={"title": "iPhone 12 case", "brand": "Apple", "category": PHONE}).json()
    assert any("accessory" in w for w in case["warnings"])
    assert case["price"] < phone["price"]


def test_unknown_category_warns(client):
    b = client.post("/price", json={"title": "mystery thing", "category": "Not/A/Category"}).json()
    assert not b["category_recognized"] and b["category_used"] == "unknown/unknown/unknown"
    assert any("Category not recognized" in w for w in b["warnings"])


def test_deal_verdicts_follow_price(client):
    base = {"title": "Nintendo Switch OLED console", "brand": "Nintendo",
            "category": "Electronics/Video Games & Consoles/Consoles", "condition": 2}
    est = client.post("/price", json=base).json()
    cheap = client.post("/deal-score", json={**base, "asking_price": round(est["low"] * 0.7, 2)}).json()
    fair = client.post("/deal-score", json={**base, "asking_price": est["price"]}).json()
    steep = client.post("/deal-score", json={**base, "asking_price": round(est["high"] * 1.5, 2)}).json()
    assert cheap["verdict"] == "great_deal" and cheap["estimated_flip_profit"] > 0
    assert fair["verdict"] == "fair" and fair["percent_vs_market"] == 0
    assert steep["verdict"] == "overpriced" and steep["estimated_flip_profit"] < 0


@pytest.mark.parametrize("body", [
    {"title": ""},                                    # title too short
    {"title": "ok title", "condition": 9},            # condition out of range
    {"title": "ok title", "asking_price": -5},        # (deal) negative price
])
def test_validation(client, body):
    path = "/deal-score" if "asking_price" in body else "/price"
    assert client.post(path, json=body).status_code == 422
