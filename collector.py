#!/usr/bin/env python3
"""
Flip Finder — eBay listing collector.

Every run:
  1. Searches eBay (Browse API) for each query in queries.json, newest listings first.
  2. Inserts new listings, updates last_seen / price for known ones, logs price changes.
  3. Checks active listings that did NOT show up in search this run (via getItem)
     to find out whether they ended. Ended listings get ended_at + end_reason.

Result: a SQLite dataset of (listing features, price history, time on market),
which is what you need to train the price model and the time-to-sell model.

Run it every few hours (cron / Task Scheduler). See README.md.
"""

import argparse
import base64
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests

API = "https://api.ebay.com"
TOKEN_URL = f"{API}/identity/v1/oauth2/token"
SEARCH_URL = f"{API}/buy/browse/v1/item_summary/search"
ITEM_URL = f"{API}/buy/browse/v1/item/"
SCOPE = "https://api.ebay.com/oauth/api_scope"
MARKETPLACE = "EBAY_US"
PAGE_SIZE = 200  # Browse API max per page

log = logging.getLogger("collector")


def now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- #
# eBay API client
# --------------------------------------------------------------------------- #
class EbayClient:
    def __init__(self, client_id, client_secret, session=None):
        self.client_id = client_id
        self.client_secret = client_secret
        self.s = session or requests.Session()
        self.token = None
        self.calls = 0

    def auth(self):
        creds = base64.b64encode(f"{self.client_id}:{self.client_secret}".encode()).decode()
        r = self.s.post(
            TOKEN_URL,
            headers={"Authorization": f"Basic {creds}",
                     "Content-Type": "application/x-www-form-urlencoded"},
            data={"grant_type": "client_credentials", "scope": SCOPE},
            timeout=30,
        )
        r.raise_for_status()
        self.token = r.json()["access_token"]

    def get(self, url, params=None, ok_statuses=(200,)):
        """GET with retries on 429/5xx. Returns (status_code, json_or_None)."""
        headers = {"Authorization": f"Bearer {self.token}",
                   "X-EBAY-C-MARKETPLACE-ID": MARKETPLACE}
        for attempt in range(5):
            self.calls += 1
            r = self.s.get(url, headers=headers, params=params, timeout=30)
            if r.status_code == 401 and attempt == 0:  # token expired mid-run
                self.auth()
                headers["Authorization"] = f"Bearer {self.token}"
                continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = 2 ** attempt * 5
                log.warning("HTTP %s, retrying in %ss", r.status_code, wait)
                time.sleep(wait)
                continue
            if r.status_code in ok_statuses:
                return r.status_code, (r.json() if r.content else None)
            return r.status_code, None
        return r.status_code, None

    def search(self, q, min_price, max_price, max_pages):
        filters = [
            "conditions:{USED}",
            "buyingOptions:{FIXED_PRICE}",
            "itemLocationCountry:US",
            f"price:[{min_price}..{max_price}]",
            "priceCurrency:USD",
        ]
        for page in range(max_pages):
            params = {"q": q, "filter": ",".join(filters), "sort": "newlyListed",
                      "limit": PAGE_SIZE, "offset": page * PAGE_SIZE}
            status, data = self.get(SEARCH_URL, params)
            if status != 200 or not data:
                log.warning("search '%s' page %d failed (HTTP %s)", q, page, status)
                return
            items = data.get("itemSummaries", [])
            yield from items
            if len(items) < PAGE_SIZE or not data.get("next"):
                return

    def get_item(self, item_id):
        """Returns (status_code, item_json). 404 means the listing is gone."""
        return self.get(ITEM_URL + quote(item_id, safe=""), ok_statuses=(200, 404))


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
    item_id              TEXT PRIMARY KEY,
    query                TEXT,
    title                TEXT,
    condition            TEXT,
    condition_id         TEXT,
    category_id          TEXT,
    category_name        TEXT,
    seller_feedback_score INTEGER,
    seller_feedback_pct  REAL,
    location_postal      TEXT,
    location_country     TEXT,
    item_url             TEXT,
    image_url            TEXT,
    image_path           TEXT,
    shipping_cost        REAL,
    original_price       REAL,     -- if eBay shows a strikethrough price
    top_rated            INTEGER,
    currency             TEXT,
    item_creation_date   TEXT,     -- when the seller listed it (from eBay)
    first_seen           TEXT,     -- when we first saw it
    last_seen            TEXT,     -- last time we confirmed it was active
    first_price          REAL,
    last_price           REAL,
    status               TEXT DEFAULT 'active',   -- active | ended
    ended_at             TEXT,     -- first time we saw it gone
    end_reason           TEXT,     -- out_of_stock (likely sold) | not_found (sold OR withdrawn)
    raw_json             TEXT      -- full first-sighting payload, for features you add later
);
CREATE TABLE IF NOT EXISTS price_history (
    item_id  TEXT,
    seen_at  TEXT,
    price    REAL,
    PRIMARY KEY (item_id, seen_at)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT,
    finished_at TEXT,
    n_seen INTEGER, n_new INTEGER, n_checked INTEGER, n_ended INTEGER,
    api_calls INTEGER
);
CREATE INDEX IF NOT EXISTS idx_status ON listings(status, last_seen);
"""


def connect(path):
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_summary(it):
    cat = (it.get("categories") or [{}])[0]
    seller = it.get("seller") or {}
    loc = it.get("itemLocation") or {}
    ship = (it.get("shippingOptions") or [{}])[0].get("shippingCost") or {}
    img = (it.get("image") or {}).get("imageUrl") or \
          ((it.get("thumbnailImages") or [{}])[0].get("imageUrl"))
    mp = ((it.get("marketingPrice") or {}).get("originalPrice") or {})
    return {
        "item_id": it["itemId"],
        "title": it.get("title"),
        "condition": it.get("condition"),
        "condition_id": it.get("conditionId"),
        "category_id": cat.get("categoryId"),
        "category_name": cat.get("categoryName"),
        "seller_feedback_score": seller.get("feedbackScore"),
        "seller_feedback_pct": _f(seller.get("feedbackPercentage")),
        "location_postal": loc.get("postalCode"),
        "location_country": loc.get("country"),
        "item_url": it.get("itemWebUrl"),
        "image_url": img,
        "shipping_cost": _f(ship.get("value")),
        "original_price": _f(mp.get("value")),
        "top_rated": int(bool(it.get("topRatedBuyingExperience"))),
        "currency": (it.get("price") or {}).get("currency"),
        "item_creation_date": it.get("itemCreationDate"),
        "price": _f((it.get("price") or {}).get("value")),
    }


def upsert(db, query, it, seen_at):
    """Returns True if this is a new listing."""
    row = parse_summary(it)
    price = row.pop("price")
    cur = db.execute("SELECT last_price, status FROM listings WHERE item_id=?", (row["item_id"],))
    existing = cur.fetchone()
    if existing is None:
        raw = json.loads(json.dumps(it))
        (raw.get("seller") or {}).pop("username", None)  # never store eBay usernames
        row.update(query=query, first_seen=seen_at, last_seen=seen_at,
                   first_price=price, last_price=price, raw_json=json.dumps(raw))
        cols = ", ".join(row)
        db.execute(f"INSERT INTO listings ({cols}) VALUES ({', '.join('?' * len(row))})",
                   list(row.values()))
        db.execute("INSERT OR IGNORE INTO price_history VALUES (?,?,?)",
                   (row["item_id"], seen_at, price))
        return True
    last_price, status = existing
    db.execute("UPDATE listings SET last_seen=?, last_price=?, status='active', "
               "ended_at=NULL, end_reason=NULL WHERE item_id=?",
               (seen_at, price, row["item_id"]))
    if price is not None and price != last_price:
        db.execute("INSERT OR IGNORE INTO price_history VALUES (?,?,?)",
                   (row["item_id"], seen_at, price))
    return False


def download_image(session, url, dest):
    try:
        r = session.get(url, timeout=20)
        if r.status_code == 200 and r.content:
            dest.write_bytes(r.content)
            return str(dest)
    except requests.RequestException as e:
        log.debug("image download failed %s: %s", url, e)
    return None


# --------------------------------------------------------------------------- #
# Main run
# --------------------------------------------------------------------------- #
def run(client, db, queries, max_pages, check_budget, images_dir=None):
    started = now_iso()
    calls_before = client.calls
    seen_ids, n_new = set(), 0

    # 1) Search
    for q in queries:
        count = 0
        for it in client.search(q["q"], q.get("min_price", 20), q.get("max_price", 3000), max_pages):
            is_new = upsert(db, q["name"], it, started)
            seen_ids.add(it["itemId"])
            count += 1
            if is_new:
                n_new += 1
                if images_dir:
                    url = parse_summary(it)["image_url"]
                    if url:
                        dest = images_dir / (it["itemId"].replace("|", "_") + ".jpg")
                        path = download_image(client.s, url, dest)
                        if path:
                            db.execute("UPDATE listings SET image_path=? WHERE item_id=?",
                                       (path, it["itemId"]))
        db.commit()
        log.info("query %-22s %5d listings", q["name"], count)

    # 2) Check active listings we didn't see this run (oldest-checked first)
    rows = db.execute("SELECT item_id FROM listings WHERE status='active' "
                      "ORDER BY last_seen ASC").fetchall()
    to_check = [r[0] for r in rows if r[0] not in seen_ids][:check_budget]
    n_ended = 0
    for item_id in to_check:
        status, item = client.get_item(item_id)
        if status == 404:
            reason = "not_found"
        elif status == 200 and item:
            avail = (item.get("estimatedAvailabilities") or [{}])[0]
            if avail.get("estimatedAvailabilityStatus") == "OUT_OF_STOCK":
                reason = "out_of_stock"
            else:
                price = _f((item.get("price") or {}).get("value"))
                old = db.execute("SELECT last_price FROM listings WHERE item_id=?",
                                 (item_id,)).fetchone()[0]
                db.execute("UPDATE listings SET last_seen=?, last_price=? WHERE item_id=?",
                           (started, price, item_id))
                if price is not None and price != old:
                    db.execute("INSERT OR IGNORE INTO price_history VALUES (?,?,?)",
                               (item_id, started, price))
                continue
        else:
            log.warning("getItem %s -> HTTP %s, skipping", item_id, status)
            continue
        db.execute("UPDATE listings SET status='ended', ended_at=?, end_reason=? WHERE item_id=?",
                   (started, reason, item_id))
        n_ended += 1
    db.commit()

    calls = client.calls - calls_before
    db.execute("INSERT INTO runs (started_at, finished_at, n_seen, n_new, n_checked, n_ended, api_calls) "
               "VALUES (?,?,?,?,?,?,?)",
               (started, now_iso(), len(seen_ids), n_new, len(to_check), n_ended, calls))
    db.commit()
    log.info("done: %d seen, %d new, %d checked, %d ended, %d API calls",
             len(seen_ids), n_new, len(to_check), n_ended, calls)
    return {"seen": len(seen_ids), "new": n_new, "checked": len(to_check),
            "ended": n_ended, "calls": calls}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Collect eBay listings for Flip Finder.")
    ap.add_argument("--db", default=str(here / "data" / "flipfinder.db"))
    ap.add_argument("--queries", default=str(here / "queries.json"))
    ap.add_argument("--max-pages", type=int, default=5,
                    help="pages of 200 per query (newest first). Default 5 = 1,000 listings")
    ap.add_argument("--check-budget", type=int, default=2500,
                    help="max getItem calls per run to check unseen listings")
    ap.add_argument("--images", action="store_true",
                    help="download each new listing's main photo (needed later for the image model)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    cid, secret = os.environ.get("EBAY_CLIENT_ID"), os.environ.get("EBAY_CLIENT_SECRET")
    if not cid or not secret:
        sys.exit("Set EBAY_CLIENT_ID and EBAY_CLIENT_SECRET (see README.md).")

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    images_dir = None
    if args.images:
        images_dir = Path(args.db).parent / "images"
        images_dir.mkdir(exist_ok=True)

    queries = json.loads(Path(args.queries).read_text())
    client = EbayClient(cid, secret)
    client.auth()
    db = connect(args.db)
    try:
        run(client, db, queries, args.max_pages, args.check_budget, images_dir)
    finally:
        db.close()


if __name__ == "__main__":
    main()
