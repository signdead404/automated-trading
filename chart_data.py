"""Data selection and local preferences for the chart workspace."""

import json
import os
from pathlib import Path

import pandas as pd


PERIODS = {"10 sessions": 10, "30 sessions": 30, "90 sessions": 90,
           "All history": None, "Custom dates": None}
PREFERENCES = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "Nifty50Research"
DEFAULT_FAVORITES = {"RELIANCE", "TCS", "INFY", "HDFCBANK", "SBIN"}


def load_preference(path, default):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


def save_preference(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


def chart_series(stock, completeness, interval, indicator, period, start="", end=""):
    sessions = PERIODS[period]
    if sessions and completeness.any():
        newest_complete = completeness.loc[completeness].index.max()
        stock = stock.loc[stock["bar_start"].dt.normalize().le(newest_complete)]
    if interval == "Session":
        stock = (stock.assign(bar_start=stock["bar_start"].dt.normalize())
                 .groupby(["ticker", "bar_start"], as_index=False)
                 .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                      close=("close", "last"), volume=("volume", "sum")))
    if indicator != "None":
        averages = (stock["close"].ewm(span=20, adjust=False, min_periods=20).mean()
                    if indicator == "EMA 20" else stock["close"].rolling(20).mean())
        stock = stock.assign(indicator=averages)
    if period == "Custom dates":
        if not start and not end:
            first, last = stock["bar_start"].iloc[[0, -1]]
            start, end = str(max(first, last - pd.Timedelta(days=30)).date()), str(last.date())
        try:
            low, high = [pd.to_datetime(value, format="%Y-%m-%d") for value in (start, end)]
        except ValueError as error:
            raise ValueError("Enter dates as YYYY-MM-DD.") from error
        stock = stock.loc[stock["bar_start"].ge(low) & stock["bar_start"].lt(high + pd.Timedelta(days=1))]
        if stock.empty:
            raise ValueError("No bars in those dates for this stock.")
    if sessions:
        dates = stock["bar_start"].dt.normalize()
        first_day = dates.drop_duplicates().iloc[-min(sessions, dates.nunique())]
        stock = stock.loc[dates.ge(first_day)]
    displayed = stock["bar_start"].dt.normalize().unique()
    partial = int((~completeness.reindex(displayed, fill_value=False)).sum())
    return stock.reset_index(drop=True), partial, start, end
