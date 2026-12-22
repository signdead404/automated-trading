"""Build a local next-session research snapshot from completed NSE sessions."""

import io
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research_checks import event_mask, session_coverage, source_segments

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".outlook-cache"
IST = timezone(timedelta(hours=5, minutes=30))
ARCHIVE = "https://archives.nseindia.com/content/cm/"
NEWS_FEED = "https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2146842.cms"
NEWS_ARCHIVE = ROOT / "outlook_news.zip"
FEATURES = ["return_1", "return_5", "return_20", "body", "range", "volatility", "relative_volume"]
BASELINE_BALANCED_ACCURACY = 0.5
NEWS_FEATURES = ["headline_count", "positive_mentions", "negative_mentions"]
ALIASES = {"RELIANCE": ("Reliance Industries", "Reliance shares"),
           "TCS": ("Tata Consultancy Services", "TCS"),
           "INFY": ("Infosys",), "SBIN": ("State Bank of India", "SBI"),
           "EICHERMOT": ("Eicher Motors",), "HDFCBANK": ("HDFC Bank",),
           "M&M": ("Mahindra & Mahindra", "Mahindra and Mahindra"),
           "TMPV": ("Tata Motors Passenger Vehicles", "TMPV"),
           "BSE": ("BSE Ltd", "BSE shares"), "ETERNAL": ("Eternal shares", "Zomato"),
           "INDIGO": ("InterGlobe Aviation", "IndiGo"), "LT": ("Larsen & Toubro", "Larsen and Toubro")}
POSITIVE = re.compile(r"\b(?:beats?|gains?|surges?|jumps?|upgrades?|growth|rallies|rises?|record profit)\b", re.I)
NEGATIVE = re.compile(r"\b(?:misses|falls?|drops?|slumps?|downgrades?|cuts?|loss(?:es)?|declines?)\b", re.I)


def fetch(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 Nifty50Research/1.0"})
    with urlopen(request, timeout=8) as response:
        return response.read()


def read_archive(day, symbols):
    filename = f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    cache = CACHE / filename
    try:
        raw = cache.read_bytes() if cache.exists() else fetch(ARCHIVE + filename)
        with ZipFile(io.BytesIO(raw)) as archive, archive.open(filename.removesuffix(".zip")) as source:
            frame = pd.read_csv(source)
        frame = frame.loc[frame["SctySrs"].eq("EQ") & frame["TckrSymb"].isin(symbols)]
        if frame.empty or not frame["TradDt"].eq(day.isoformat()).all():
            return None
        if not cache.exists():
            cache.write_bytes(raw)
        return frame.rename(columns={
            "TckrSymb": "ticker", "TradDt": "date", "FinInstrmNm": "company",
            "OpnPric": "open", "HghPric": "high", "LwPric": "low", "ClsPric": "close",
            "TtlTradgVol": "volume",
        })[["ticker", "date", "company", "open", "high", "low", "close", "volume"]]
    except (HTTPError, URLError, OSError, BadZipFile, KeyError, ValueError):
        return None


def current_prices(symbols, now):
    CACHE.mkdir(exist_ok=True)
    last_day = now.date() - timedelta(days=int(now.time() < time(15, 30)))
    days = [last_day - timedelta(days=offset) for offset in range(45)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda day: read_archive(day, symbols), days))
    reports = [report for report in results if report is not None]
    if not reports:
        raise RuntimeError("No completed NSE daily reports were reachable.")
    daily = pd.concat(reports, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"])
    companies = daily.drop_duplicates("ticker").set_index("ticker")["company"].to_dict()
    return daily, companies


def historical_prices():
    bars = pd.read_csv(ROOT / "hourly_ohlcv.csv.gz", parse_dates=["bar_start"])
    bars = bars.sort_values(["ticker", "bar_start"])
    coverage = session_coverage(bars)
    complete = coverage.loc[coverage].index
    bars = bars.assign(date=bars["bar_start"].dt.normalize())
    bars = bars.set_index(["date", "ticker"]).loc[
        lambda frame: frame.index.isin(complete)
    ].reset_index()
    return (bars
            .groupby(["ticker", "date"], as_index=False)
            .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                 close=("close", "last"), volume=("volume", "sum"),
                 source=("source", "first"), sources=("source", "nunique"))
            .query("sources == 1").drop(columns="sources"))


def price_features(prices):
    prices = prices.sort_values(["ticker", "date"]).copy()
    segments = source_segments(prices["ticker"], prices["date"], prices["open"], prices["close"],
                               prices.get("source"))
    groups = prices.groupby([prices["ticker"], segments], sort=False)
    close = groups["close"]
    for horizon in [1, 5, 20]:
        prices[f"return_{horizon}"] = (prices["close"] / close.shift(horizon) - 1).clip(-0.30, 0.30)
    prices["body"] = (prices["close"] / prices["open"] - 1).clip(-0.30, 0.30)
    prices["range"] = (prices["high"] / prices["low"] - 1).clip(0, 0.30)
    prices["volatility"] = groups["return_1"].transform(lambda x: x.rolling(10).std())
    volume = groups["volume"].transform(lambda x: x.shift().rolling(10).median())
    prices["relative_volume"] = np.log((prices["volume"] / volume.clip(lower=1)).clip(0.001, 100))
    calendar = sorted(prices["date"].unique())
    previous = dict(zip(calendar[1:], calendar))
    continuous = groups["date"].shift().eq(prices["date"].map(previous))
    complete = continuous.groupby([prices["ticker"], segments]).transform(lambda x: x.rolling(20).sum().eq(20))
    next_date = dict(zip(calendar, calendar[1:]))
    prices["next_date"] = groups["date"].shift(-1)
    prices["up"] = close.shift(-1).gt(prices["close"]).astype(int)
    prices.loc[~prices["next_date"].eq(prices["date"].map(next_date)), "up"] = np.nan
    return prices.loc[complete & ~event_mask(prices["ticker"], prices["date"])].replace(
        [np.inf, -np.inf], np.nan
    ).dropna(subset=FEATURES)


def company_patterns(companies):
    patterns = {}
    for ticker, company in companies.items():
        name = re.sub(r"\s+(?:LTD\.?|LIMITED)\s*$", "", str(company), flags=re.I)
        aliases = ALIASES.get(ticker, ()) + ((name,) if len(name) >= 5 else ())
        if aliases:
            patterns[ticker] = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, aliases)) + r")(?!\w)", re.I)
    return patterns


def archive_news(patterns):
    if not NEWS_ARCHIVE.exists():
        return None
    with ZipFile(NEWS_ARCHIVE) as archive:
        parts = [pd.read_csv(archive.open(name), usecols=["Date", "Headline"])
                 for name in archive.namelist() if name.endswith(".csv")]
    news = pd.concat(parts, ignore_index=True).dropna().drop_duplicates()
    news["date"] = pd.to_datetime(news["Date"], format="%d-%m-%Y", errors="coerce")
    news = news.dropna(subset=["date"])
    matched = []
    for ticker, pattern in patterns.items():
        headlines = news.loc[news["Headline"].str.contains(pattern), ["date", "Headline"]].copy()
        headlines["ticker"] = ticker
        headlines["headline_count"] = 1
        headlines["positive_mentions"] = headlines["Headline"].str.contains(POSITIVE).astype(int)
        headlines["negative_mentions"] = headlines["Headline"].str.contains(NEGATIVE).astype(int)
        matched.append(headlines)
    matched = pd.concat(matched, ignore_index=True)
    rows = matched.groupby(["date", "ticker"], as_index=False)[NEWS_FEATURES].sum()
    return rows, news["date"].min(), news["date"].max(), len(matched)


def compare_news(prices, patterns):
    archive = archive_news(patterns)
    if archive is None:
        return None
    counts, first, last, matches = archive
    sample = prices.loc[prices["date"].between(first + pd.Timedelta(days=3), last)].copy()
    sample[NEWS_FEATURES] = 0
    for lag in (1, 2, 3):
        shifted = counts.assign(date=counts["date"] + pd.Timedelta(days=lag))
        aligned = sample[["date", "ticker"]].merge(shifted, how="left", on=["date", "ticker"])
        sample[NEWS_FEATURES] += aligned[NEWS_FEATURES].fillna(0).to_numpy()
    cutoff = pd.Timestamp("2024-07-01")
    train = sample.loc[sample["next_date"].lt(cutoff)]
    test = sample.loc[sample["date"].ge(cutoff) & sample["next_date"].le(last)]
    if len(train) < 100 or len(test) < 100 or not matches:
        return None
    comparison = []
    for name, columns in [("Price only", FEATURES), ("Price + archived headlines", FEATURES + NEWS_FEATURES)]:
        model = fit_model(train, columns)
        prediction = model.predict_proba(test[columns])[:, 1]
        comparison.append({
            "model": name,
            "balanced_accuracy": balanced_accuracy_score(test["up"], prediction > 0.5),
            "brier": brier_score_loss(test["up"], prediction),
            "roc_auc": roc_auc_score(test["up"], prediction),
        })
    return {"rows": comparison, "examples": len(test), "matched_headlines": matches,
            "baseline_balanced_accuracy": BASELINE_BALANCED_ACCURACY,
            "start": str(test["date"].min().date()), "end": str(test["date"].max().date())}


def fit_model(train, columns):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(train[columns], train["up"])


def score_rows(model, latest_rows):
    scores = latest_rows[["ticker", "close"]].copy()
    scores["probability_up"] = model.predict_proba(latest_rows[FEATURES])[:, 1]
    return scores.sort_values("probability_up", ascending=False).to_dict("records")


def score_fingerprints(train, latest_rows, model):
    def frame_hash(frame, columns):
        payload = frame[columns].to_csv(index=False, float_format="%.17g", lineterminator="\n")
        return sha256(payload.encode("utf-8")).hexdigest()

    scaler, classifier = model.steps[0][1], model.steps[1][1]
    fitted = {
        "features": FEATURES,
        "scaler_parameters": scaler.get_params(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "classifier_parameters": classifier.get_params(),
        "classes": classifier.classes_.tolist(),
        "coefficients": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
    }
    encoded = json.dumps(fitted, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema": 1,
        "training_rows": len(train),
        "training_data_sha256": frame_hash(train, ["ticker", "date", "next_date", *FEATURES, "up"]),
        "scoring_data_sha256": frame_hash(latest_rows, ["ticker", "date", "close", *FEATURES]),
        "model_sha256": sha256(encoded).hexdigest(),
        "scikit_learn": sklearn.__version__,
    }


def recent_headlines(patterns, now):
    try:
        root = ElementTree.fromstring(fetch(NEWS_FEED))
    except (OSError, ElementTree.ParseError):
        return None
    items = []
    for item in root.findall("./channel/item"):
        headline = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "").astimezone(IST)
        except (ValueError, TypeError):
            continue
        if not now - timedelta(days=3) <= published <= now or not headline:
            continue
        if "share price highlights" in headline.casefold():
            continue
        tickers = [ticker for ticker, pattern in patterns.items() if pattern.search(headline)]
        if not tickers and re.search(r"\b(?:Nifty|Sensex|Dalal Street|Indian equities)\b", headline, re.I):
            tickers = ["Market"]
        for ticker in tickers:
            items.append({"ticker": ticker, "headline": headline, "published": published.isoformat(),
                          "url": link})
    return sorted(items, key=lambda item: item["published"], reverse=True)


def write_snapshot(snapshot):
    target = ROOT / "next_session_outlook.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(target)


def main():
    now = datetime.now(IST)
    symbols = set(pd.read_csv(ROOT / "constituents.csv")["Symbol"])
    historical = price_features(historical_prices()).dropna(subset=["up"])
    snapshot = {"generated": now.isoformat(), "rows": [], "headlines": None, "news_comparison": None,
                "score_fingerprints": None}
    try:
        recent, companies = current_prices(symbols, now)
    except RuntimeError as error:
        snapshot["status"] = str(error)
        write_snapshot(snapshot)
        print(snapshot["status"], flush=True)
        return
    patterns = company_patterns(companies)
    snapshot["news_comparison"] = compare_news(historical, patterns)
    snapshot["headlines"] = recent_headlines(patterns, now)
    recent_features = price_features(recent)
    latest = recent["date"].max()
    snapshot["price_date"] = str(latest.date())
    if (now.date() - latest.date()).days > 3:
        snapshot["status"] = "The latest verified NSE close is stale. Forecasts are hidden."
    else:
        latest_rows = recent_features.loc[recent_features["date"].eq(latest)].copy()
        if latest_rows.empty:
            snapshot["status"] = "The latest NSE close has insufficient consecutive history for forecasts."
        else:
            train = historical.loc[historical["next_date"].le(latest)]
            model = fit_model(train, FEATURES)
            snapshot["rows"] = score_rows(model, latest_rows)
            snapshot["score_fingerprints"] = score_fingerprints(train, latest_rows, model)
            snapshot["status"] = ("Experimental price-only scores. Select a stock to explore it. "
                                  "Headlines are context and do not affect the ranking.")
    write_snapshot(snapshot)
    print(f"{snapshot['price_date']}: {len(snapshot['rows'])} stocks; "
          f"{len(snapshot['headlines'] or [])} matched recent headlines", flush=True)
    print(snapshot["news_comparison"], flush=True)


if __name__ == "__main__":
    main()
