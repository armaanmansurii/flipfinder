"""Flip Finder API.

Run from the project folder:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs to try it.
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .predictor import CONDITIONS, DEFAULT_MODEL, PricePredictor, deal_verdict

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.time()
    state["model"] = PricePredictor(os.environ.get("FLIPFINDER_MODEL", DEFAULT_MODEL))
    state["load_seconds"] = round(time.time() - t, 2)
    yield
    state.clear()


app = FastAPI(title="Flip Finder API", version="0.1.0", lifespan=lifespan,
              description="Resale price estimates and deal scores from the Flip Finder v1 price model.")


class Listing(BaseModel):
    title: str = Field(..., min_length=2, max_length=200, examples=["iPhone 13 Pro 128GB unlocked"])
    description: str = Field("", max_length=5000, examples=["Great condition, small scratch on the back, battery 89%"])
    brand: str | None = Field(None, max_length=100, examples=["Apple"])
    category: str | None = Field(None, max_length=200, description="One of GET /categories",
                                 examples=["Electronics/Cell Phones & Accessories/Cell Phones & Smartphones"])
    condition: int = Field(3, ge=1, le=5, description="1 New, 2 Like new, 3 Good, 4 Fair, 5 Poor")
    seller_pays_shipping: bool = False


class DealRequest(Listing):
    asking_price: float = Field(..., gt=0, le=100_000, examples=[350])
    fee_rate: float = Field(0.10, ge=0, le=0.5, description="Marketplace fee when you resell (0.10 = 10%)")
    shipping_cost: float = Field(0.0, ge=0, le=1000, description="What you'd pay to ship it when reselling")


class PriceResponse(BaseModel):
    price: float
    low: float
    high: float
    range_coverage: float = Field(description="Share of real sale prices that fall inside low-high (from validation)")
    condition_label: str
    brand_used: str
    brand_recognized: bool
    category_used: str
    category_recognized: bool
    warnings: list[str]


class DealResponse(PriceResponse):
    asking_price: float
    verdict: str
    label: str
    percent_vs_market: float
    estimated_flip_profit: float
    profit_assumptions: dict


def _price(listing: Listing) -> tuple[PriceResponse, object]:
    if "model" not in state:
        raise HTTPException(503, "Model not loaded")
    est = state["model"].predict(listing.model_dump())
    resp = PriceResponse(price=est.price, low=est.low, high=est.high, range_coverage=est.coverage,
                         condition_label=CONDITIONS[listing.condition], brand_used=est.brand_used,
                         brand_recognized=est.brand_recognized, category_used=est.category_used,
                         category_recognized=est.category_recognized, warnings=est.warnings)
    return resp, est


@app.get("/health")
def health():
    return {"status": "ok" if "model" in state else "loading", "model": "price_v1_full",
            "trained_on": "Mercari Price Suggestion Challenge listings (US, ~2018)",
            "known_limits": ["Products released after ~2018 (e.g. PS5, recent iPhones) are priced from older look-alikes.",
                             "Prices aren't adjusted for inflation since 2018."],
            "load_seconds": state.get("load_seconds")}


@app.get("/categories", response_model=list[str])
def categories(q: str = Query("", max_length=100, description="Filter, e.g. 'phones'"),
               limit: int = Query(50, ge=1, le=2000)):
    return state["model"].search_categories(q, limit)


@app.post("/price", response_model=PriceResponse)
def price(listing: Listing):
    return _price(listing)[0]


@app.post("/deal-score", response_model=DealResponse)
def deal_score(req: DealRequest):
    resp, est = _price(req)
    deal = deal_verdict(req.asking_price, est, req.fee_rate, req.shipping_cost)
    return DealResponse(**resp.model_dump(), asking_price=req.asking_price, **deal)
