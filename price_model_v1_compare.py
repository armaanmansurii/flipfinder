"""Which feature groups earn their place? Same model, one group at a time. Validation only.

Run from the project folder after price_model_v1.ipynb, which creates models/price_v1_fast.joblib.
    python price_model_v1_compare.py                  # every group (about 20 minutes on an M-series Mac)
    python price_model_v1_compare.py all all+general  # just the groups named
"""
import sys, time, warnings
import numpy as np, pandas as pd, scipy.sparse as sp, lightgbm as lgb, joblib
from sklearn.model_selection import KFold
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from price_features import load_frames, hand_features, PriceStats, DETECTOR_COLS, SPEC_COLS, GENERAL_COLS

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
SEED, K = 42, 20_000
GROUPS = {"base": ([], False), "+detector": (DETECTOR_COLS, False), "+specs": (SPEC_COLS, False), "+price stats": ([], True),
          "+general": (GENERAL_COLS, False), "all": (DETECTOR_COLS + SPEC_COLS, True), "all+general": (DETECTOR_COLS + SPEC_COLS + GENERAL_COLS, True)}
wanted = sys.argv[1:] or list(GROUPS)
unknown = [g for g in wanted if g not in GROUPS]
if unknown:
    sys.exit(f"unknown groups {unknown}; choose from {list(GROUPS)}")

t0 = time.time()
train, val, _test, _extra = load_frames()
del _test, _extra
y_tr, y_va = train.y.values, val.y.values
H_tr, H_va = hand_features(train), hand_features(val)
print(f"hand features {time.time()-t0:.0f}s", flush=True)
rates = H_tr[DETECTOR_COLS + GENERAL_COLS[:-1] + ["lux_title", "gold"]].astype(bool).mean().round(4).to_dict()
print("share of training listings with each flag:", rates, flush=True)

ps = PriceStats()
T_tr = ps.fit_transform(train, H_tr, y_tr)
T_va = ps.transform(val, H_va)

m = joblib.load("models/price_v1_fast.joblib")
def base(f):
    return sp.hstack([m["tf_name"].transform(f["name"]), m["tf_desc"].transform(f["item_description"]),
                      m["ohe"].transform(f[m["cat_cols"]].astype(str))]).tocsr().astype(np.float32)
X_tr, X_va = base(train), base(val)
mk = lambda: Ridge(alpha=3.0, solver="sag", max_iter=200, random_state=SEED)
oof = np.zeros(len(y_tr))
for a, b in KFold(5, shuffle=True, random_state=SEED).split(X_tr):
    oof[b] = mk().fit(X_tr[a], y_tr[a]).predict(X_tr[b])
r_va = m["ridge"].predict(X_va)
sel = SelectKBest(f_regression, k=K).fit(X_tr, y_tr)
A, B = sel.transform(X_tr), sel.transform(X_va)
print(f"base ready {time.time()-t0:.0f}s", flush=True)

def fit(cols, stats):
    pa, pb = [A, sp.csr_matrix(oof[:, None])], [B, sp.csr_matrix(r_va[:, None])]
    if cols:
        # missing values (e.g. no storage size) are stored as -1
        pa.append(sp.csr_matrix(H_tr[cols].fillna(-1).values)); pb.append(sp.csr_matrix(H_va[cols].fillna(-1).values))
    if stats:
        pa.append(sp.csr_matrix(T_tr)); pb.append(sp.csr_matrix(T_va))
    Xa, Xb = sp.hstack(pa).tocsr().astype(np.float32), sp.hstack(pb).tocsr().astype(np.float32)
    g = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.1, num_leaves=127, min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.5, reg_lambda=1.0, random_state=SEED, n_jobs=4, verbose=-1)
    t = time.time()
    g.fit(Xa, y_tr, eval_set=[(Xb, y_va)], eval_metric="rmse", callbacks=[lgb.early_stopping(50, verbose=False)])
    return g, g.predict(Xb), g.best_iteration_, (time.time() - t) / 60

price = val.price.values
cat1 = val.cat1.values
flagged = (H_va[GENERAL_COLS[:-1]].values > 0).any(axis=1)
preds, rows = {}, []
for name in wanted:
    cols, stats = GROUPS[name]
    g, p, it, mins = fit(cols, stats)
    preds[name] = p
    q = np.expm1(p)
    def rm(mask): return float(np.sqrt(np.mean((p[mask] - y_va[mask]) ** 2)))
    rows.append({"set": name, "iter": it, "min": round(mins, 1), "RMSLE": rm(np.ones(len(p), bool)), "MAE": np.abs(q - price).mean(),
                 "RMSLE <$10": rm(price < 10), "RMSLE $10-25": rm((price >= 10) & (price < 25)), "RMSLE $100+": rm(price >= 100),
                 "RMSLE any general flag": rm(flagged), "pred/actual <$10": float(np.median(q[price < 10] / price[price < 10])),
                 "2x+ all": (q >= 2 * price).mean() * 100})
    print(pd.DataFrame(rows).round(4).tail(1).to_string(header=len(rows) == 1), flush=True)
    if cols and name in ("+general", "all+general"):
        gain = g.booster_.feature_importance("gain")
        added = cols + ([f"{k}_{s}" for k in ps.keys for s in ("mean", "count")] if stats else [])
        share = pd.Series(gain[K + 1:] / gain.sum(), index=added)
        print(f"\n{name}: gain share of the general-goods features:")
        print(share[GENERAL_COLS].sort_values(ascending=False).round(4).to_string())

print("\nFULL TABLE")
print(pd.DataFrame(rows).round(3).to_string())
print(f"\nn: <$10 {(price < 10).sum()}, $10-25 {((price >= 10) & (price < 25)).sum()}, $100+ {(price >= 100).sum()}, any general flag {flagged.sum()}")

print("\nRMSLE by top-level category:")
by_cat = pd.DataFrame({name: pd.Series((p - y_va) ** 2).groupby(cat1).mean() ** 0.5 for name, p in preds.items()})
by_cat.insert(0, "n", pd.Series(cat1).value_counts())
print(by_cat.sort_values("n", ascending=False).round(3).to_string())

last = wanted[-1]
q = np.expm1(preds[last])
print(f"\nCalibration of '{last}' by predicted price (median actual/pred, n):")
b = pd.cut(q, [0, 10, 25, 50, 100, 150, 250, 500, 1e9])
print(pd.DataFrame({"a": price / q, "b": b}).groupby("b", observed=True)["a"].agg(["median", "count"]).round(2).to_string())
print(f"total {(time.time()-t0)/60:.1f} min")
