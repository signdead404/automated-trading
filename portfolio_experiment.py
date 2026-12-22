"""Evaluate cost-aware stock ranking with a shared ₹2,000 paper account."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from paper_execution import paper_trade
from policy_experiment import load_examples, training_rewards
from paper_forward import setup_prices
from research_checks import event_mask, source_segments
from technical_indicators import technical_features

ROOT = Path(__file__).resolve().parent
BUDGET = 2000
OUTPUT = ROOT / "portfolio_policy_comparison"


def early_entry_examples(path):
    raw = pd.read_csv(path, parse_dates=["bar_start"])
    bars = setup_prices(raw.loc[raw.bar_start.lt("2026-04-01")])
    bars = bars.sort_values(["ticker", "bar_start"]).reset_index(drop=True)
    segments = source_segments(bars.ticker, bars.session, bars.open, bars.close, bars.source)
    previous_close = bars.groupby([bars.ticker, segments]).close.shift()
    gaps = bars.open / previous_close - 1
    session = bars.groupby(["ticker", "session"])
    entry = session.open.shift(-1)
    exit_price = session.close.transform("last")
    valid = (bars.slot.eq(0) & session.slot.shift(-1).eq(1) & session.slot.transform("last").eq(5)
             & ~event_mask(bars.ticker, bars.session) & gaps.notna())
    rows = bars.loc[valid, ["ticker", "session", "bar_start", "close"]].reset_index(drop=True)
    indicators = technical_features(bars, rows, expanded=True)
    market_gap = gaps.groupby(bars.bar_start).transform("median").loc[valid]
    observable = np.column_stack((
        np.log(bars.close.loc[valid] / bars.open.loc[valid]),
        np.log(bars.high.loc[valid] / bars.low.loc[valid]), gaps.loc[valid],
        gaps.loc[valid] - market_gap, np.log(rows.close),
    ))
    rows["next_bar_start"] = rows.bar_start + pd.Timedelta(hours=1)
    rows["next_open"] = entry.loc[valid].to_numpy()
    rows["next_close"] = exit_price.loc[valid].to_numpy()
    rows["planned_exit"] = rows.session + pd.Timedelta(hours=15, minutes=15)
    adjusted = rows.ticker.eq("KOTAKBANK") & rows.session.lt("2026-01-14")
    nominal = bars.loc[bars.ticker.eq("KOTAKBANK") & bars.source.eq("kaggle.zip"), "bar_start"]
    rows.loc[adjusted & ~rows.bar_start.isin(nominal), ["close", "next_open", "next_close"]] *= 5
    observable[:, -1] = np.log(rows.close)
    ready = indicators.notna().all(axis=1).to_numpy()
    rows = rows.loc[ready]
    direction = rows.next_close.gt(rows.close).to_numpy()
    return observable[ready], direction, rows, indicators.loc[ready]


def compare(early_entry=False):
    results, trades = [], []
    datasets = {"Yahoo": ROOT.parent / "NIFTY50-Paper-Test" / "yahoo_hourly.csv.gz",
                "Project archive": ROOT / "hourly_ohlcv.csv.gz"}
    for dataset, path in datasets.items():
        for hold in ((True,) if early_entry else (False, True)):
            if early_entry:
                horizon = "10:15 to 15:15"
                x, direction, rows, indicators = early_entry_examples(path)
            else:
                horizon = "Hold to 15:15" if hold else "One hour"
                x, direction, rows, indicators = load_examples(path, hold, indicators="expanded", full_history=True)
            features = np.column_stack((x, indicators))
            train_mask = rows.session.lt("2025-10-01").to_numpy()
            history = rows.loc[train_mask]
            reward, feasible, filled = training_rewards(history, BUDGET)
            net_rupees = reward * BUDGET / 10_000
            training = features[train_mask]
            methods = {
                "Ridge net profit": make_pipeline(StandardScaler(), Ridge(alpha=30)),
                "Boosted net profit": HistGradientBoostingRegressor(max_iter=90, max_leaf_nodes=9,
                                                                   min_samples_leaf=150, l2_regularization=5,
                                                                   random_state=42),
            }
            for model in methods.values():
                model.fit(training[feasible], net_rupees[feasible])
            direction_model = make_pipeline(StandardScaler(), LogisticRegression())
            direction_model.fit(x[train_mask], direction[train_mask])
            for split, start, end in (
                ("Validation", "2025-10-01", "2026-01-01"),
                ("Later replay", "2026-01-01", "2026-04-01"),
            ):
                mask = (rows.session.ge(start) & rows.session.lt(end)).to_numpy()
                subset = rows.loc[mask]
                forecasts = {name: model.predict(features[mask]) for name, model in methods.items()}
                variants = [(name, rank, 2., daily, 1)
                            for (name, rank), daily in product(forecasts.items(), (True, False))]
                variants.extend([
                    ("Direction logistic", direction_model.decision_function(x[mask]), 0., True, 2),
                    ("Cash baseline", np.zeros(len(subset)), 0., False, 1),
                ])
                for name, scores, cutoff, daily, cap in variants:
                    rule = "Daily attempt" if daily else "Selective"
                    if daily and early_entry:
                        cutoff = -np.inf
                    result, ledger, _ = paper_trade(subset, scores, cutoff, BUDGET,
                                                    require_daily_attempt=daily, max_trades=cap)
                    key = {"dataset": dataset, "split": split, "horizon": horizon, "strategy": name, "rule": rule}
                    results.append({**key, **result})
                    trades.extend({**key, **trade} for trade in ledger)
            print(f"{dataset} · {horizon} evaluated", flush=True)
    output = ROOT / "early_entry_comparison" if early_entry else OUTPUT
    output.mkdir(exist_ok=True)
    scores = pd.DataFrame(results)
    scores.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(trades).to_csv(output / "trades.csv", index=False)
    ranking = scores.groupby(["strategy", "horizon", "rule", "split"]).agg(
        mean_return=("net_pct", "mean"), worst_return=("net_pct", "min"), trades=("trades", "sum"))
    ranking.to_csv(output / "summary.csv")
    print(ranking.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early-entry", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        compare(args.early_entry)
