# Flip Finder

Helps people flip **used goods of any kind** (clothing, home goods, toys, collectibles, electronics and more) by
predicting what an item sells for and how likely it is to sell.

| Part | Status |
|---|---|
| Price model v1 (Mercari) | Trained on the full data, with test results below |
| Demand model v0 (Avito) | Runs on a 300K sample, full run pending |
| eBay data collector | **On hold:** eBay rejected the developer account, so the scheduled job is stopped |
| Real sold-outcome data | Needed for any "this will sell" claim; see *Next data* at the bottom |

---

# eBay data collector (on hold)

Snapshots used eBay listings every few hours into a SQLite database. Over time you get, for every listing: its
features, its price history, and **how long it stayed on the market**. That's training data for the price model and
the time-to-sell (survival) model.

`queries.json` still holds the original electronics-only searches (iPhones, AirPods, PS5, Switch, iPad, MacBook). If
eBay access comes back, widen them to the categories Flip Finder covers.

## 1. Get eBay API keys (≈15 min)

1. Sign up at https://developer.ebay.com and create an application.
2. Create a **Production** keyset. (Sandbox only has fake data, so it's useless for this project.)
3. eBay will ask about **Marketplace Account Deletion** notifications before enabling production
   keys. This collector doesn't store any eBay usernames (only seller feedback numbers), so
   choose the option saying you don't persist eBay user data and apply for the exemption.
4. Copy your **App ID (Client ID)** and **Cert ID (Client Secret)**.

## 2. Install and run

```bash
cd flipfinder
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export EBAY_CLIENT_ID="your-app-id"
export EBAY_CLIENT_SECRET="your-cert-id"

python collector.py --images        # first run
```

Data goes into `data/flipfinder.db`, with photos in `data/images/`.

**Use `--images` from day one.** Listing photos disappear once a listing ends, so if you don't
save them now, you can't train the image model later.

## 3. Run it on a schedule (this is the important part)

Time-on-market is only as accurate as how often you check, so every 4 hours is a good default.

**Mac/Linux (cron):** run `crontab -e` and add:
```
0 */4 * * * cd /path/to/flipfinder && EBAY_CLIENT_ID=xxx EBAY_CLIENT_SECRET=yyy .venv/bin/python collector.py --images >> data/collector.log 2>&1
```
Your laptop has to be awake for cron to fire. If it sleeps a lot, use an always-on machine
(an old laptop, a Raspberry Pi, or a ~$5/month cloud VM).

## 4. API budget

The Browse API's default limit is about 5,000 calls/day. Each run uses roughly:
- 8 queries × up to 5 pages = **≤40 search calls**
- up to `--check-budget` (default 2,500) **getItem calls** to check listings that didn't show up in search

At 6 runs/day, lower the check budget so you stay under the limit:
`--check-budget 700` → about 6 × 740 ≈ 4,400 calls/day. Check
`SELECT * FROM runs` to see real usage per run.

## 5. What's in the database

| table | what |
|---|---|
| `listings` | one row per listing: title, condition, category, seller feedback, shipping, photo, `first_seen`, `last_seen`, `first_price`, `last_price`, `status`, `ended_at`, `end_reason`, raw JSON |
| `price_history` | each time a listing's price changed (price drops are a strong signal) |
| `runs` | stats for every collection run |

**Labels for the time-to-sell model**
- `time_on_market = ended_at − item_creation_date` (or `first_seen` if missing)
- `end_reason = 'out_of_stock'` → most likely **sold** (strong label)
- `end_reason = 'not_found'` → sold **or** withdrawn by the seller (noisy label; hand-check a sample)
- `status = 'active'` → hasn't sold yet, which is a **censored** observation in survival-analysis terms.
  Don't drop these. Survival models (Kaplan–Meier, Cox, gradient-boosted survival) are built for them.

Quick check:
```bash
sqlite3 data/flipfinder.db "SELECT query, status, end_reason, COUNT(*) FROM listings GROUP BY 1,2,3;"
```

## Notes
- Keep the data for training your own models; don't republish eBay listings or photos.
- Search results include accessories and junk ("box only", "for parts"). The price floors in
  `queries.json` cut most of it out. Clean up the rest when you build features.

---

# Price model v0 (Mercari), do this while eBay approves your account

1. Download `train.tsv.7z` from https://www.kaggle.com/c/mercari-price-suggestion-challenge/data
   (accept the competition rules first) and put it in `data/mercari/`.
2. Install and open:
   ```bash
   source .venv/bin/activate          # created by setup_mac.sh, or: python3 -m venv .venv
   pip install -r requirements-ml.txt
   jupyter notebook price_model_v0.ipynb
   ```
3. Run all cells. With `SAMPLE = 400_000` it took about 3 hours 20 minutes on an M-series Mac, almost all of it LightGBM.
   v1 below is much faster.

---

# Price model v1 (Mercari, full data)

`price_model_v1_full.ipynb` trains on all ~1.4M Mercari listings except v0's validation and test rows, so the scores
compare directly with v0.

- **Features (`price_features.py`):** v0's TF-IDF and one-hot, plus:
  - Ridge's out-of-fold prediction as a feature.
  - Brand and category price statistics (out-of-fold).
  - Accessory, parts and damage flags.
  - Electronics specs (storage, generation).
  - Luxury and gold flags.
- **Speed:** keeping the top 20,000 text columns makes LightGBM run in about 50 minutes on 1.4M rows. v0 took over
  3 hours on 320K.
- **Prediction intervals:** 10% and 90% quantile models, calibrated on half of validation.

| Test set (40,000 listings, scored once) | RMSLE | MAE | Median % error |
|---|---:|---:|---:|
| Comps baseline (category + brand + condition median) | 0.5688 | $12.19 | 33.3% |
| v0 ensemble | 0.4465 | $10.03 | 27.6% |
| **v1** | **0.4109** | **$9.03** | **24.9%** |

The true price fell inside the predicted 10–90% range for **80.2%** of test listings, against an 80% target. For
items predicted above $250, true prices land above the range more often than below it.

**Scripts:**
- `price_model_v1_test.py`: the one-time test score. Don't use it to tune anything.
- `price_model_v1_eval.py`: validation results by category, subcategory and price band.
- `price_model_v1_compare.py`: tries feature groups one at a time, including `GENERAL_COLS` (size, tags, materials,
  condition words, bundles). On a 400K sample they didn't help: validation RMSLE 0.4452 without them and 0.4451
  with them. The TF-IDF text features already pick up words like "NWT" and "size". The saved model doesn't use them.

**Where v1 is weakest (validation, all goods):**
- **Categories:** Vintage & Collectibles (RMSLE 0.53) and Other (0.50) do worst. Women's and men's clothing do best
  (0.39).
- **Subcategories:** handbags, video games, toys and jewelry are the hardest (about 0.48).
- **Cheap items:** items listed under $10 are predicted at a median of 1.34x their asking price, and 13% at double or
  more. It's worst in Vintage & Collectibles and Home. Part of this comes from grouping by actual price, but their
  median error, 35%, is still higher than for $10–25 items, at 21%.

**Limits:**
- **Old prices:** Mercari's data is from about 2018, and its prices are asking prices, not sale prices.
- **Expensive items:** the model still misses most items over $100.
- **Cheap items:** error is high for items under $10, about a quarter of listings, relative to their price.

---

# Demand model v0 (Avito)

Predicts how likely a listing is to sell, which is the second half of Flip Finder after price. It's trained on the
public **Avito Demand Prediction Challenge** data: about 1.5M Russian classified ads from March 2017.

- **Target:** `deal_probability`, Avito's own 0–1 estimate that an ad led to a deal. It's a probability, not a sold
  or not-sold label, and 65% of ads are exactly 0.
- **Metrics:** RMSE (the competition metric), plus AUC for "any deal vs none" (`deal_probability > 0`).
- **Features:**
  - Character n-gram TF-IDF on titles, which handles Russian word endings, and word TF-IDF on descriptions.
  - Price and log price, and **price relative to the market median** for the same category + `param_1`.
  - Text lengths, has-image flag, `item_seq_number`, day of week, and one-hot categoricals.
- **Models:** Ridge, then LightGBM (cross-entropy objective) using Ridge's out-of-fold prediction as a feature.
  Early stopping and blend weight are chosen on validation.
- **Split:** 80/10/10, made on the full file before sampling, so the test rows are fixed. The test set is only
  scored when `SAMPLE = None`.

## Run it
1. Download `train.csv.zip` from https://www.kaggle.com/c/avito-demand-prediction/data (accept the competition
   rules first) and put it in `data/avito/`.
2. Run `demand_model_v0.ipynb` with the `.venv` from above. Progress and memory go to `models/demand_v0.log`.
3. Outputs: `models/demand_v0.joblib` and `models/demand_v0_results.csv`.

## Results so far (300K sample, validation only)
| Model | RMSE | AUC (any deal) |
|---|---:|---:|
| Global mean | 0.2593 | 0.500 |
| Category + parent + user type mean | 0.2406 | 0.737 |
| Ridge | 0.2291 | 0.751 |
| **LightGBM** | **0.2231** | **0.779** |

Blending didn't help, so LightGBM is the final model. Predictions are well calibrated on validation. The sample
run took 6–33 minutes, depending on how loaded the Mac was.

**Price vs demand:** holding everything else fixed, the model predicts phones at about 27% deal probability when
priced at 0.3x the market median, 19% at market and 13% at 3x. That's the "cheaper sells more likely" curve the app
can show. It's a model what-if learned from correlations, not a controlled experiment.

**Limits:**
- **Old data:** these are 2017 Russian classified ads, not eBay, so use it to build and test the pipeline.
- **Random split:** the same sellers can appear in train and test, so scores may be a little optimistic for new
  sellers.
- **Unvalidated price signal:** the price-relative-to-market signal is only as good as the category + `param_1`
  medians.

---

# Next data

Mercari and Avito are good for building the pipeline, but neither records real sales: Mercari has asking prices,
and Avito's `deal_probability` is Avito's own estimate. A claim like "items we rate 'likely to sell' sold 85% of the
time" needs real outcomes.

- **Best:** log your own flips, or partner with flippers. Record item, category, brand, condition, listed price,
  final price, date listed, date sold, and whether it sold.
- **eBay:** appeal or reapply for API access. It's still the best match for used goods.
- **Etsy:** not usable as is. Its API terms bar using API data for analytics or machine learning without Etsy's
  written authorization.
- **Avoid:** scraping marketplaces whose terms forbid it, like Facebook Marketplace and Poshmark.

---

# API (price estimates + deal scores)

A FastAPI service that wraps `models/price_v1_full.joblib`. The iOS app will call this.

**Run it** (from this folder; needs the trained model in `models/`, see "Using the trained model"):
```bash
source .venv/bin/activate
pip install -r api/requirements.txt
uvicorn api.main:app --reload
```
Open http://127.0.0.1:8000/docs to try every endpoint in the browser.

| Endpoint | What it does |
|---|---|
| `GET /health` | Model status, what it was trained on and its known limits |
| `GET /categories?q=phones` | Category names the model knows (send one of these as `category`) |
| `POST /price` | Listing → predicted price + 80% range + warnings (accessory, parts, damage, bundle, unknown brand/category) |
| `POST /deal-score` | Same + `asking_price` → verdict (`great_deal` / `good_deal` / `fair` / `pricey` / `overpriced`), % vs market, estimated flip profit after fees |

Example:
```bash
curl -X POST localhost:8000/deal-score -H 'content-type: application/json' -d '{
  "title": "Nintendo Switch OLED", "brand": "Nintendo",
  "category": "Electronics/Video Games & Consoles/Consoles", "condition": 2, "asking_price": 180}'
```

**Tests:** `pytest -q tests/` (10 tests against the real model, ~2 s).

**Known limits:** the price model is trained on Mercari listings from ~2018, so products released later (PS5, recent iPhones)
are priced from older look-alikes, and prices aren't inflation-adjusted. The 80% ranges are wide for electronics, which reflects
real uncertainty from title-only listings. The Avito demand model isn't served: it learned from Russian-language ads, so it
can't score English listings.
