"""Which feature groups earn their place? Same model, one group at a time. Validation only.

Run from the project folder after price_model_v1.ipynb, which creates models/price_v1_fast.joblib.
Takes about 16 minutes on an M-series Mac.
"""
import sys, time, warnings
import numpy as np, pandas as pd, scipy.sparse as sp, lightgbm as lgb, joblib
from sklearn.model_selection import KFold
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from price_features import load_frames, hand_features, PriceStats, DETECTOR_COLS, SPEC_COLS

warnings.filterwarnings("ignore")
SEED, K = 42, 20_000
t0 = time.time()
train, val, _test, _extra = load_frames()
del _test, _extra
y_tr, y_va = train.y.values, val.y.values
H_tr, H_va = hand_features(train), hand_features(val)
print(f"hand features {time.time()-t0:.0f}s", flush=True)
print("rates on train:", H_tr[DETECTOR_COLS + ["lux_title", "gold"]].mean().round(4).to_dict(), "| storage known", round(H_tr.storage_gb.notna().mean(), 4), "| generation known", round(H_tr.generation.notna().mean(), 4), flush=True)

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

GROUPS = {"base": ([], False), "+detector": (DETECTOR_COLS, False), "+specs": (SPEC_COLS, False),
          "+price stats": ([], True), "all": (DETECTOR_COLS + SPEC_COLS, True)}

def fit(cols, stats):
    pa, pb = [A, sp.csr_matrix(oof[:, None])], [B, sp.csr_matrix(r_va[:, None])]
    if cols:
        # missing specs are stored as -1
        pa.append(sp.csr_matrix(H_tr[cols].fillna(-1).values)); pb.append(sp.csr_matrix(H_va[cols].fillna(-1).values))
    if stats:
        pa.append(sp.csr_matrix(T_tr)); pb.append(sp.csr_matrix(T_va))
    Xa, Xb = sp.hstack(pa).tocsr().astype(np.float32), sp.hstack(pb).tocsr().astype(np.float32)
    g = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.1, num_leaves=127, min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.5, reg_lambda=1.0, random_state=SEED, n_jobs=4, verbose=-1)
    t = time.time()
    g.fit(Xa, y_tr, eval_set=[(Xb, y_va)], eval_metric="rmse", callbacks=[lgb.early_stopping(50, verbose=False)])
    return g, g.predict(Xb), g.best_iteration_, (time.time() - t) / 60

pt_any = H_va[[c for c in SPEC_COLS if c.startswith("pt_")]].any(axis=1).values
acc = H_va.acc_title.values == 1
price = val.price.values
el = (val.cat1 == "Electronics").values
core = pt_any & ~acc
preds, rows = {}, []
for name, (cols, stats) in GROUPS.items():
    g, p, it, mins = fit(cols, stats)
    preds[name] = p
    q = np.expm1(p)
    def rm(mask): return float(np.sqrt(np.mean((p[mask] - y_va[mask]) ** 2)))
    bad = (H_va.dmg_tech.values == 1) | (H_va.parts_tech.values == 1)
    rows.append({"set": name, "iter": it, "min": round(mins, 1), "RMSLE": rm(np.ones(len(p), bool)), "MAE": np.abs(q - price).mean(),
                 "RMSLE $100+": rm(price >= 100), "elec $100+": rm(el & (price >= 100)), "tech": rm(core), "tech $100+": rm(core & (price >= 100)),
                 "recall $100": (q[price >= 100] >= 100).mean() * 100, "precision $100": (price[q >= 100] >= 100).mean() * 100, "n pred $100+": int((q >= 100).sum()),
                 "2x+ all": (q >= 2 * price).mean() * 100, "2x+ tech": (q[core] >= 2 * price[core]).mean() * 100, "2x+ bad": (q[bad] >= 2 * price[bad]).mean() * 100})
    print(pd.DataFrame(rows).round(4).tail(1).to_string(header=len(rows) == 1), flush=True)
    if name == "all":
        gain = g.booster_.feature_importance("gain")
        n_extra = len(cols) + T_tr.shape[1]
        names = cols + [f"{k}_{s}" for k in ps.keys for s in ("mean", "count")]
        print("\nTop added features by gain share:")
        print(pd.Series(gain[-n_extra:] / gain.sum(), index=names).sort_values(ascending=False).head(14).round(4).to_string())
        print("Ridge feature gain share:", round(gain[K] / gain.sum(), 4))

print("\nFULL TABLE"); pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string())
print("\nn: tech", int(core.sum()), "tech $100+", int((core & (price >= 100)).sum()), "bad", int(((H_va.dmg_tech.values == 1) | (H_va.parts_tech.values == 1)).sum()))

p = preds["all"]; q = np.expm1(p)
print("\nCalibration of 'all' by predicted price (actual/pred median, n):")
b = pd.cut(q, [0, 10, 25, 50, 100, 150, 250, 500, 1e9])
print(pd.DataFrame({"a": price / q, "b": b}).groupby("b", observed=True)["a"].agg(["median", "count"]).round(2).to_string())
print("\nNamed false bargains (price, base -> all):")
for nm in ["David Yurman Bracelet Jewerly Pouch", "GoPro Hero 4 waterproof back piece", "Mac book case 13 inch", "iPhone 5c parts", "IPHONE5 32 gb BROKEN"]:
    i = np.where(val.name.values == nm)[0][0]
    print(f"  {nm}: ${price[i]:.0f} | ${np.expm1(preds['base'][i]):.0f} -> ${q[i]:.0f}")
print(f"total {(time.time()-t0)/60:.1f} min")
