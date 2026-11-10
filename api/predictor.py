"""Loads models/price_v1_full.joblib and turns one listing into a price estimate.

Mirrors the inference steps in price_model_v1_eval.py, so the API predicts exactly what the evaluated model predicts.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # the pickled PriceStats object lives in price_features.py
from price_features import hand_features  # noqa: E402

DEFAULT_MODEL = ROOT / "models" / "price_v1_full.joblib"
UNKNOWN_CATEGORY = "unknown/unknown/unknown"

# Mercari's condition scale, which the model was trained on
CONDITIONS = {1: "New", 2: "Like new", 3: "Good", 4: "Fair", 5: "Poor"}


@dataclass
class PriceEstimate:
    price: float
    low: float
    high: float
    coverage: float
    brand_used: str
    brand_recognized: bool
    category_used: str
    category_recognized: bool
    warnings: list[str]


class PricePredictor:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download it with:  gh release download v1-model -D models")
        self.m = joblib.load(path)
        ohe = self.m["ohe"]
        cats = dict(zip(self.m["cat_cols"], ohe.categories_))
        self._brands = {b.lower(): b for b in cats["brand_name"]}
        self._categories = {c.lower(): c for c in cats["category_name"]}
        self.categories = sorted(c for c in cats["category_name"] if c != UNKNOWN_CATEGORY)
        self.coverage = float(self.m.get("coverage", 0.8))

    # --- input normalisation --------------------------------------------------------------
    def _brand(self, brand: str | None) -> tuple[str, bool]:
        key = (brand or "").strip().lower()
        if not key or key == "unknown":
            return "unknown", False
        if key in self._brands:
            return self._brands[key], True
        return brand.strip(), False

    def _category(self, category: str | None) -> tuple[str, bool]:
        key = (category or "").strip().lower()
        if key in self._categories and key != UNKNOWN_CATEGORY:
            return self._categories[key], True
        return UNKNOWN_CATEGORY, False

    def search_categories(self, query: str = "", limit: int = 50) -> list[str]:
        q = query.strip().lower()
        hits = [c for c in self.categories if q in c.lower()] if q else self.categories
        return hits[:limit]

    # --- prediction -----------------------------------------------------------------------
    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        parts = df["category_name"].str.split("/", n=2, expand=True).reindex(columns=[0, 1, 2]).fillna("unknown")
        df["cat1"], df["cat2"], df["cat3"] = parts[0], parts[1], parts[2]
        return df

    def predict_many(self, listings: list[dict]) -> list[PriceEstimate]:
        rows, meta = [], []
        for item in listings:
            brand, brand_ok = self._brand(item.get("brand"))
            cat, cat_ok = self._category(item.get("category"))
            rows.append({"name": item["title"], "item_description": item.get("description") or "",
                         "brand_name": brand, "category_name": cat,
                         "item_condition_id": int(item.get("condition", 3)),
                         "shipping": int(bool(item.get("seller_pays_shipping", False)))})
            meta.append((brand, brand_ok, cat, cat_ok))

        df = self._frame(rows)
        m = self.m
        H = hand_features(df)
        X = sp.hstack([m["tf_name"].transform(df["name"]), m["tf_desc"].transform(df["item_description"]),
                       m["ohe"].transform(df[m["cat_cols"]].astype(str))]).tocsr().astype(np.float32)
        r = m["ridge"].predict(X)
        Xb = sp.hstack([m["sel"].transform(X), sp.csr_matrix(r[:, None]),
                        sp.csr_matrix(H[m["hand_cols"]].fillna(-1).values),
                        sp.csr_matrix(m["stats"].transform(df, H))]).tocsr().astype(np.float32)
        p = m["W"] * r + (1 - m["W"]) * m["gbm"].predict(Xb)
        qa, qb = m["q_lo"].predict(Xb), m["q_hi"].predict(Xb)
        lo = np.minimum(np.minimum(qa, qb) - m["Q"], p)
        hi = np.maximum(np.maximum(qa, qb) + m["Q"], p)

        out = []
        for i, (brand, brand_ok, cat, cat_ok) in enumerate(meta):
            warnings = []
            if H["acc_title"].iat[i]:
                warnings.append("Looks like an accessory (case, charger, etc.), not the device itself.")
            if H["parts_tech"].iat[i]:
                warnings.append("Looks like it's sold for parts or repair.")
            if H["dmg_tech"].iat[i]:
                warnings.append("Mentions damage (cracked, broken, locked, etc.).")
            if H["bundle"].iat[i]:
                warnings.append("Looks like a bundle or lot; the estimate is for the whole listing.")
            if not cat_ok:
                warnings.append("Category not recognized, so the estimate is less reliable. Pick one from /categories.")
            if not brand_ok and brand != "unknown":
                warnings.append(f"Brand '{brand}' wasn't in the training data, so it's treated as unknown.")
            out.append(PriceEstimate(
                price=round(float(np.expm1(p[i])), 2), low=round(float(np.expm1(lo[i])), 2),
                high=round(float(np.expm1(hi[i])), 2), coverage=self.coverage,
                brand_used=brand, brand_recognized=brand_ok, category_used=cat, category_recognized=cat_ok,
                warnings=warnings))
        return out

    def predict(self, listing: dict) -> PriceEstimate:
        return self.predict_many([listing])[0]


def deal_verdict(asking: float, est: PriceEstimate, fee_rate: float = 0.10, ship_cost: float = 0.0) -> dict:
    """Where the asking price sits relative to the model's price and range, plus a rough resale profit."""
    # Thresholds use % vs the predicted price first; the range edges only upgrade to the extreme verdicts,
    # so a narrow range can't turn "7% over" into "overpriced".
    vs_market = asking / est.price - 1 if est.price > 0 else 0.0
    if asking <= est.low and vs_market <= -0.15:
        verdict, label = "great_deal", "Great deal: below the usual price range"
    elif vs_market <= -0.15:
        verdict, label = "good_deal", "Good deal: noticeably under market"
    elif vs_market <= 0.10:
        verdict, label = "fair", "Fair price: about what these sell for"
    elif asking > est.high and vs_market > 0.15:
        verdict, label = "overpriced", "Overpriced: above the usual price range"
    else:
        verdict, label = "pricey", "A bit high: above what these usually sell for"
    resale_net = est.price * (1 - fee_rate) - ship_cost
    return {"verdict": verdict, "label": label, "percent_vs_market": round(vs_market * 100, 1),
            "estimated_flip_profit": round(resale_net - asking, 2),
            "profit_assumptions": {"resell_at": est.price, "fee_rate": fee_rate, "shipping_cost": ship_cost}}
