"""How models/price_v1_full.joblib does across ALL kinds of goods. Validation only; the test set is never read.

Run from the project folder: python price_model_v1_eval.py
"""
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from price_features import hand_features, load_frames

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220, "display.max_colwidth", 60)

m = joblib.load("models/price_v1_full.joblib")
_train, val, _test, _extra = load_frames()
del _train, _test, _extra
y = val.y.values

H = hand_features(val)
X = sp.hstack([m["tf_name"].transform(val["name"]), m["tf_desc"].transform(val["item_description"]),
               m["ohe"].transform(val[m["cat_cols"]].astype(str))]).tocsr().astype(np.float32)
r = m["ridge"].predict(X)
Xb = sp.hstack([m["sel"].transform(X), sp.csr_matrix(r[:, None]), sp.csr_matrix(H[m["hand_cols"]].fillna(-1).values),
                sp.csr_matrix(m["stats"].transform(val, H))]).tocsr().astype(np.float32)
p = m["W"] * r + (1 - m["W"]) * m["gbm"].predict(Xb)
lo = np.minimum(m["q_lo"].predict(Xb), m["q_hi"].predict(Xb)) - m["Q"]
hi = np.maximum(m["q_lo"].predict(Xb), m["q_hi"].predict(Xb)) + m["Q"]

ev = pd.DataFrame({"name": val.name.values, "cat1": val.cat1.values, "cat2": val.cat2.values, "price": val.price.values,
                   "pred": np.expm1(p), "err": p - y, "inside": (y >= lo) & (y <= hi)})
ev["abs_err"] = (ev.pred - ev.price).abs()
ev["band"] = pd.cut(ev.price, [0, 10, 25, 50, 100, 250, np.inf], labels=["<$10", "$10-25", "$25-50", "$50-100", "$100-250", "$250+"])


def summary(g):
    return pd.Series({"n": len(g), "share %": len(g) / len(ev) * 100, "RMSLE": np.sqrt((g.err ** 2).mean()), "MAE $": g.abs_err.mean(),
                      "median % err": (g.abs_err / g.price).median() * 100, "pred/actual": (g.pred / g.price).median(),
                      "% pred 2x+": (g.pred >= 2 * g.price).mean() * 100, "in 10-90% range": g.inside.mean() * 100})


print(f"Overall (validation, {len(ev):,} listings): RMSLE {np.sqrt((ev.err ** 2).mean()):.4f} | MAE ${ev.abs_err.mean():.2f} | in range {ev.inside.mean()*100:.1f}%")
print("\nBy top-level category, worst RMSLE first:")
print(ev.groupby("cat1")[list(ev.columns)].apply(summary).sort_values("RMSLE", ascending=False).round(2).to_string())
print("\nBy price band:")
print(ev.groupby("band", observed=True)[list(ev.columns)].apply(summary).round(2).to_string())
print("\nBy subcategory (25 largest), worst RMSLE first:")
sub = ev.assign(sub=ev.cat1 + " / " + ev.cat2).groupby("sub")[list(ev.columns)].apply(summary)
print(sub.sort_values("n", ascending=False).head(25).sort_values("RMSLE", ascending=False).round(2).to_string())
print("\nCheap items (<$10) by top-level category: is the overpricing everywhere?")
print(ev[ev.price < 10].groupby("cat1")[list(ev.columns)].apply(summary)[["n", "RMSLE", "pred/actual", "% pred 2x+"]].sort_values("n", ascending=False).round(2).to_string())
