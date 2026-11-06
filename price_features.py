"""Data loading and hand-built features for the Flip Finder price model (v1)."""
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

SEED = 42
V0_SAMPLE = 400_000


def load_frames(data_dir="data/mercari"):
    """Return (train, val, test, extra).

    train/val/test are exactly v0's rows, so scores stay comparable and the test set stays unseen.
    extra is every other listing: add it to train for a full-data run, and val/test don't move.
    """
    df = pd.read_csv(os.path.join(data_dir, "train.tsv"), sep="\t")
    df = df[df.price > 0].copy()
    df["name"] = df["name"].fillna("")
    df["brand_name"] = df["brand_name"].fillna("unknown")
    df["category_name"] = df["category_name"].fillna("unknown/unknown/unknown")
    df["item_description"] = df["item_description"].fillna("").replace("No description yet", "")
    cats = df["category_name"].str.split("/", n=2, expand=True).reindex(columns=[0, 1, 2]).fillna("unknown")
    df["cat1"], df["cat2"], df["cat3"] = cats[0], cats[1], cats[2]
    df["y"] = np.log1p(df["price"])
    sampled = df.sample(V0_SAMPLE, random_state=SEED)
    extra = df.drop(sampled.index)
    train, rest = train_test_split(sampled, test_size=0.2, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED)
    return train, val, test, extra


# --- detector: parts, accessories and damage -------------------------------------------------
ACCESSORY = re.compile(r"\b(?:cases?|covers?|chargers?|charging pad|cables?|cords?|adapters?|protectors?|skins?|stickers?|decals?|"
                       r"docks?|mounts?|holders?|pouch(?:es)?|dust ?bags?|insoles?|straps?|watch ?bands?|otter ?box|landing gear|"
                       r"back piece|sd card|memory card|stylus)\b")
INCLUDED = re.compile(r"(?:\bwith\b|\bw/|\band\b|\bplus\b|&|\+|\bincludes?\b|\bincluding\b|\bfree\b|\bcomes\b|\bbundle\b)[^,]{0,25}$")
PARTS = re.compile(r"\b(?:for parts|parts only|parts|replacement|repair|housing|digitizer|logic board|motherboard|box only|empty box|just the box)\b")
DAMAGE = re.compile(r"\b(?:broken|cracked|cracks?|shattered|damaged?|defective|not working|doesn'?t work|does not work|won'?t turn on|"
                    r"water damage|icloud lock(?:ed)?|blacklisted|bad esn)\b")
NEGATED = re.compile(r"(?:\bno\b|\bnot\b|\bnever\b|\bwithout\b|\bnone\b|n't\b|\bfree of\b|\bzero\b|\bany\b)[^.,!;]{0,20}$")
DAMAGE_NOISE = re.compile(r"responsible|shipping|shipment|in transit|tracking|broken in\b|protect|prevent|accident")


def _is_accessory(title):
    return any(not INCLUDED.search(title[:m.start()]) for m in ACCESSORY.finditer(title))


def _is_damaged(text):
    for m in DAMAGE.finditer(text):
        window = text[max(0, m.start() - 40):m.end() + 25]
        if not NEGATED.search(text[:m.start()]) and not DAMAGE_NOISE.search(window):
            return True
    return False


# --- product specs ---------------------------------------------------------------------------
PRODUCT_TYPES = {
    "iphone": r"i\s?phone", "ipad": r"i\s?pad", "macbook": r"mac\s?book", "apple_watch": r"apple watch|iwatch",
    "airpods": r"air\s?pods?", "playstation": r"playstation|\bps\s?[2345]\b", "xbox": r"x\s?box", "switch": r"nintendo switch",
    "galaxy": r"galaxy", "laptop": r"laptop|notebook|chromebook|gaming pc|desktop", "camera": r"\bdslr\b|\bcanon\b|\bnikon\b|gopro|go pro",
}
PRODUCT_RX = {k: re.compile(v) for k, v in PRODUCT_TYPES.items()}
STORAGE = re.compile(r"\b(\d{1,4})\s?(gbs?|gigs?|g|tb)\b")
VALID_GB = {8, 16, 32, 64, 128, 256, 512, 1024, 2048}
LUXURY = re.compile(r"louis vuitton|\blv\b|chanel|gucci|prada|hermes|herm[eè]s|saint laurent|\bysl\b|tiffany|cartier|rolex|movado|"
                    r"burberry|fendi|dior|balenciaga|valentino|david yurman|yeezy|supreme|christian louboutin|louboutin")
GOLD = re.compile(r"\b(?:10|14|18|24)\s?k(?:t|arat)?\b|solid gold")


def _product_type(title):
    for key, rx in PRODUCT_RX.items():
        if rx.search(title):
            return key
    return "none"


def _storage_gb(text):
    found = []
    for num, unit in STORAGE.findall(text):
        gb = int(num) * (1024 if unit == "tb" else 1)
        if gb in VALID_GB:
            found.append(gb)
    return max(found) if found else np.nan


def _generation(title, kind):
    """A number that orders models within a product line, or NaN."""
    if kind == "iphone":
        m = re.search(r"i\s?phone\s?(\d{1,2})\s?(s|c)?\b", title)
        if m:
            return int(m.group(1)) + {"s": .5, "c": .2}.get(m.group(2), 0)
        if re.search(r"i\s?phone\s?(?:x|10)\b", title):
            return 10.0
    elif kind == "galaxy":
        m = re.search(r"\b(?:s|note)\s?(\d{1,2})\b", title)
        if m:
            return float(m.group(1))
    elif kind == "playstation":
        m = re.search(r"(?:playstation|ps)\s?([2345])\b", title)
        if m:
            return float(m.group(1))
    elif kind == "xbox":
        return 2.0 if re.search(r"\bone\b", title) else 1.0 if "360" in title else np.nan
    elif kind == "macbook":
        m = re.search(r"\b(20[01]\d)\b", title)
        if m:
            return float(m.group(1))
    return np.nan


# --- general goods: size, tags, materials, condition words, bundles ----------------------------
SIZE = re.compile(r"\b(?:size|sz)\s?(?:xxs|xs|s|m|l|xl|xxl|xxxl|\d{1,2}(?:\.5)?(?:t|m)?)\b|\bos\b|\bone size\b")
NWT = re.compile(r"\bnwt\b|\bbnwt\b|new with tags?|tags? (?:still )?attached")
NWOT = re.compile(r"\bnwot\b|new without tags?")
PREMIUM_MATERIAL = re.compile(r"\b(?:genuine leather|leather|cashmere|silk|merino|wool|suede|sterling|925|alpaca|mohair|linen|solid wood|hardwood)\b")
CHEAP_MATERIAL = re.compile(r"\b(?:faux|pleather|plastic|acrylic|polyester|costume jewelry)\b")
COND_POS = re.compile(r"\b(?:like new|excellent condition|mint condition|barely used|barely worn|worn once|never worn|never used|brand new|unopened)\b")
COND_NEG = re.compile(r"\b(?:stains?|stained|holes?|tears?|torn|ripped|pilling|flaws?|faded|fading|scratch(?:es|ed)?|missing|worn out|heavily used)\b")
BUNDLE = re.compile(r"\b(?:lot of|bundle|set of)\b|\b\d+\s?(?:pcs|pieces|pairs|items)\b")
BUNDLE_QTY = re.compile(r"\b(?:lot of|set of)\s?(\d{1,3})\b|\b(\d{1,3})\s?(?:pcs|pieces|pairs|items)\b")


def _count_unnegated(rx, text):
    return sum(1 for m in rx.finditer(text) if not NEGATED.search(text[:m.start()]))


def _bundle_qty(text):
    m = BUNDLE_QTY.search(text)
    return float(m.group(1) or m.group(2)) if m else np.nan


DETECTOR_COLS = ["acc_title", "parts_tech", "dmg_tech"]
# Not used by models/price_v1_full.joblib, which only reads its stored hand_cols; try them with price_model_v1_compare.py
GENERAL_COLS = ["has_size", "nwt", "nwot", "premium_material", "cheap_material", "cond_pos", "cond_neg", "bundle", "bundle_qty"]
SPEC_COLS = ["storage_gb", "generation", "is_pro", "is_plus", "is_air", "is_mini", "unlocked", "sealed", "lux_title", "gold",
             "authentic", "name_len", "desc_len", "rm_count"] + [f"pt_{k}" for k in PRODUCT_TYPES]


def hand_features(frame):
    """Row-wise features that use no labels, so they're safe to compute on any split."""
    t = frame["name"].str.lower()
    d = frame["item_description"].str.lower()
    pt = t.map(_product_type)
    tech = (frame["cat1"] == "Electronics").values | (pt != "none").values
    out = pd.DataFrame(index=frame.index)

    out["acc_title"] = t.map(_is_accessory).astype(float)
    out["parts_tech"] = t.map(lambda s: bool(PARTS.search(s))).astype(float) * tech
    out["dmg_tech"] = (t.map(_is_damaged) | d.map(_is_damaged)).astype(float) * tech

    st = t.map(_storage_gb)
    out["storage_gb"] = st.where(st.notna(), d.map(_storage_gb))
    out["generation"] = [_generation(s, k) for s, k in zip(t, pt)]
    out["is_pro"] = t.str.contains(r"\bpro\b", regex=True).astype(float)
    out["is_plus"] = t.str.contains(r"\bplus\b|\d\+", regex=True).astype(float)
    out["is_air"] = t.str.contains(r"\bair\b", regex=True).astype(float)
    out["is_mini"] = t.str.contains(r"\bmini\b", regex=True).astype(float)
    full = t + " " + d
    out["unlocked"] = full.str.contains(r"\bunlocked\b", regex=True).astype(float)
    out["sealed"] = full.str.contains(r"\bsealed\b|new in box|\bnib\b|\bbnib\b", regex=True).astype(float)
    out["lux_title"] = t.map(lambda s: bool(LUXURY.search(s))).astype(float)
    out["gold"] = t.map(lambda s: bool(GOLD.search(s))).astype(float)
    out["authentic"] = full.str.contains(r"\bauthentic\b|\bgenuine\b", regex=True).astype(float)
    out["name_len"] = t.str.len().astype(float)
    out["desc_len"] = d.str.len().astype(float)
    out["rm_count"] = d.str.count(r"\[rm\]").astype(float)
    for k in PRODUCT_TYPES:
        out[f"pt_{k}"] = (pt == k).astype(float)

    out["has_size"] = full.map(lambda s: bool(SIZE.search(s))).astype(float)
    out["nwt"] = full.map(lambda s: bool(NWT.search(s))).astype(float)
    out["nwot"] = full.map(lambda s: bool(NWOT.search(s))).astype(float)
    out["premium_material"] = full.map(lambda s: len(PREMIUM_MATERIAL.findall(s))).astype(float)
    out["cheap_material"] = full.map(lambda s: len(CHEAP_MATERIAL.findall(s))).astype(float)
    out["cond_pos"] = full.map(lambda s: _count_unnegated(COND_POS, s)).astype(float)
    out["cond_neg"] = full.map(lambda s: _count_unnegated(COND_NEG, s)).astype(float)
    out["bundle"] = t.map(lambda s: bool(BUNDLE.search(s))).astype(float)
    out["bundle_qty"] = t.map(_bundle_qty)
    out["_product_key"] = pt + "|" + out["generation"].fillna(-1).astype(str) + "|" + out["is_pro"].astype(int).astype(str) + "|" + out["is_plus"].astype(int).astype(str)
    return out


# --- price statistics ------------------------------------------------------------------------
class PriceStats:
    """Smoothed mean log price per group. Training rows get out-of-fold values, so no row sees its own price."""

    def __init__(self, keys=("brand_name", "category_name", "cat3", "_product_key"), smooth=10, seed=SEED):
        self.keys, self.smooth, self.seed = list(keys), smooth, seed

    def _table(self, s, y):
        g = pd.DataFrame({"k": s.values, "y": y}).groupby("k")["y"].agg(["sum", "count"])
        return (g["sum"] + self.smooth * self.mean_) / (g["count"] + self.smooth), np.log1p(g["count"])

    @staticmethod
    def _frame(frame, hand):
        return frame.assign(_product_key=hand["_product_key"])

    def fit_transform(self, frame, hand, y):
        f = self._frame(frame, hand)
        self.mean_ = float(np.mean(y))
        out = np.full((len(f), len(self.keys) * 2), np.nan)
        for j, key in enumerate(self.keys):
            for a, b in KFold(5, shuffle=True, random_state=self.seed).split(f):
                m, c = self._table(f[key].iloc[a], y[a])
                vals = f[key].iloc[b]
                out[b, 2 * j] = vals.map(m).fillna(self.mean_).values
                out[b, 2 * j + 1] = vals.map(c).fillna(0).values
        self.tables_ = {key: self._table(f[key], y) for key in self.keys}
        return out

    def transform(self, frame, hand):
        f = self._frame(frame, hand)
        out = np.zeros((len(f), len(self.keys) * 2))
        for j, key in enumerate(self.keys):
            m, c = self.tables_[key]
            out[:, 2 * j] = f[key].map(m).fillna(self.mean_).values
            out[:, 2 * j + 1] = f[key].map(c).fillna(0).values
        return out
