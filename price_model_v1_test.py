"""Final test-set score for models/price_v1_full.joblib. Nothing is fitted or tuned on test.

Run from the project folder: python price_model_v1_test.py
"""
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from price_features import SPEC_COLS, hand_features, load_frames

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

m = joblib.load("models/price_v1_full.joblib")
base_train, val, test, extra = load_frames()
del val
y = test.y.values
price = test.price.values


def score(name, p, mask=None):
    mask = np.ones(len(p), bool) if mask is None else mask
    t, q = price[mask], np.expm1(p[mask])
    return {"model": name, "n": int(mask.sum()), "RMSLE": round(float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2))), 4),
            "MAE $": round(float(np.mean(np.abs(q - t))), 2), "median % err": round(float(np.median(np.abs(q - t) / t) * 100), 1)}


def comps_baseline(train):
    """v0's category + brand + condition median, with the same fallbacks."""
    def table(keys):
        g = train.groupby(keys)["y"].agg(["median", "count"])
        return g[g["count"] >= 5]["median"]

    keys_full = ["category_name", "brand_name", "item_condition_id"]
    keys_cat = ["category_name", "item_condition_id"]
    p = table(keys_full).reindex(pd.MultiIndex.from_frame(test[keys_full])).values
    q = table(keys_cat).reindex(pd.MultiIndex.from_frame(test[keys_cat])).values
    return np.where(np.isnan(p), np.where(np.isnan(q), train.y.median(), q), p)


base_v0 = comps_baseline(base_train)
base_full = comps_baseline(pd.concat([base_train, extra]))

H = hand_features(test)
T = m["stats"].transform(test, H)
X = sp.hstack([m["tf_name"].transform(test["name"]), m["tf_desc"].transform(test["item_description"]),
               m["ohe"].transform(test[m["cat_cols"]].astype(str))]).tocsr().astype(np.float32)
r = m["ridge"].predict(X)
Xb = sp.hstack([m["sel"].transform(X), sp.csr_matrix(r[:, None]), sp.csr_matrix(H[m["hand_cols"]].fillna(-1).values),
                sp.csr_matrix(T)]).tocsr().astype(np.float32)
p = m["W"] * r + (1 - m["W"]) * m["gbm"].predict(Xb)

results = pd.DataFrame([score("comps baseline (320k rows, as v0)", base_v0), score("comps baseline (1.4M rows)", base_full),
                        score("v1 full", p)])
print("TEST SET\n", results.to_string(index=False))
results.to_csv("models/price_v1_full_test_results.csv", index=False)

pt = H[[c for c in SPEC_COLS if c.startswith("pt_")]].any(axis=1).values
tech = pt & (H.acc_title.values == 0)
el = (test.cat1 == "Electronics").values
print("\nBY GROUP, baseline (1.4M) vs v1")
rows = []
for name, mask in {"$100+": price >= 100, "$250+": price >= 250, "Electronics": el, "Electronics $100+": el & (price >= 100),
                   "Tech products": tech, "Tech products $100+": tech & (price >= 100)}.items():
    a, b = score(name, base_full, mask), score(name, p, mask)
    rows.append({"group": name, "n": a["n"], "base RMSLE": a["RMSLE"], "v1 RMSLE": b["RMSLE"], "base MAE": a["MAE $"], "v1 MAE": b["MAE $"]})
print(pd.DataFrame(rows).to_string(index=False))

q = np.expm1(p)
print(f"\nActual $100+ predicted $100+: {(q[price >= 100] >= 100).mean()*100:.1f}% | predicted $100+ that are $100+: {(price[q >= 100] >= 100).mean()*100:.1f}% | n predicted $100+: {(q >= 100).sum()}")

lo_raw, hi_raw = m["q_lo"].predict(Xb), m["q_hi"].predict(Xb)
lo_raw, hi_raw = np.minimum(lo_raw, hi_raw), np.maximum(lo_raw, hi_raw)
lo, hi = lo_raw - m["Q"], hi_raw + m["Q"]
ev = pd.DataFrame({"price": price, "pred": q, "lo": np.clip(np.expm1(lo), 0, None), "hi": np.expm1(hi), "y": y, "lo_log": lo, "hi_log": hi,
                   "lo_raw": lo_raw, "hi_raw": hi_raw, "p": p, "tech": tech})
ev["inside"] = (ev.y >= ev.lo_log) & (ev.y <= ev.hi_log)
ev["pb"] = pd.cut(ev.pred, [0, 10, 25, 50, 100, 150, 250, 500, 1e9], labels=["<$10", "$10-25", "$25-50", "$50-100", "$100-150", "$150-250", "$250-500", "$500+"])


def cover(g):
    return pd.Series({"n": len(g), "inside %": g.inside.mean() * 100, "below %": (g.y < g.lo_log).mean() * 100, "above %": (g.y > g.hi_log).mean() * 100,
                      "median pred": g.pred.median(), "median low": g.lo.median(), "median high": g.hi.median()})


print(f"\n10-90% RANGE (target 80%) | calibration adjustment {m['Q']:+.3f}")
print(f"Inside before calibration: {((y >= lo_raw) & (y <= hi_raw)).mean()*100:.1f}%")
print(pd.DataFrame({"All": cover(ev), "Tech products": cover(ev[ev.tech]), "Actual $100+": cover(ev[ev.price >= 100]), "Predicted $100+": cover(ev[ev.pred >= 100])}).T.round(1).to_string())
print("\nBy predicted price:")
print(ev.groupby("pb", observed=True)[list(ev.columns)].apply(cover).round(1).to_string())
print(f"\nPrediction outside its own range: {((p < lo) | (p > hi)).mean()*100:.1f}% of listings")
