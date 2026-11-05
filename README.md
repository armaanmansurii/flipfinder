# Flip Finder — data collector

Snapshots used eBay listings (iPhones, AirPods, PS5, Switch, iPad, MacBook) every few hours into
a SQLite database. Over time you get, for every listing: its features, its price history, and
**how long it stayed on the market**. That's your training data for the price model and the
time-to-sell (survival) model.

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
3. Run all cells. With `SAMPLE = 400_000` it takes a few minutes on an M-series Mac.
   Set `SAMPLE = None` for the full dataset once everything works.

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
