"""Archive queries shared independently of the desktop UI."""

from pathlib import Path

import pandas as pd

from research_checks import session_coverage


class OverviewArchive:
    def __init__(self, path: Path):
        bars = pd.read_csv(path, parse_dates=["bar_start"]).sort_values("bar_start")
        self.freshness = bars["bar_start"].max()
        self.ticker_count = bars["ticker"].nunique()
        bars["session"] = bars["bar_start"].dt.normalize()
        complete = session_coverage(bars)
        self.completeness = complete
        self.all_stocks = dict(tuple(bars.groupby("ticker", sort=True)))
        bars = bars.join(complete, on=["session", "ticker"])
        daily = bars.loc[bars["complete"]].groupby(["session", "ticker"]).agg(
            open=("open", "first"), close=("close", "last"), volume=("volume", "sum")
        ).reset_index()
        daily["move"] = daily["close"] / daily["open"] - 1
        self.sessions = tuple(sorted(complete.index.unique("session"), reverse=True))
        self.by_day = dict(tuple(daily.groupby("session")))
        self.empty = daily.iloc[:0]
        self.by_stock = dict(tuple(bars.loc[bars["complete"]].groupby("ticker")))

    def stocks(self, day):
        return self.by_day.get(day, self.empty)

    def is_complete(self, day):
        return bool(self.ticker_count and len(self.stocks(day)) == self.ticker_count)

    @property
    def latest(self):
        return next((day for day in self.sessions if self.is_complete(day)), None)

    def chart(self, ticker, day, sessions=10):
        bars = self.by_stock[ticker]
        bars = bars.loc[bars["session"].le(day)]
        dates = bars["session"].drop_duplicates().tail(sessions)
        return bars.loc[bars["session"].isin(dates)]
