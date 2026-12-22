"""Chronological Yahoo Finance paper backtest, separate from the dashboard."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from paper_execution import DAILY_CAP, SLIPPAGE, affordable, charges, paper_trade
from experiment import SEED, hourly_examples, train_classical, train_neural
from walk_forward import models as walk_models

START_VALIDATION = pd.Timestamp("2025-10-01")
START_TEST = pd.Timestamp("2026-01-01")
END_TEST = pd.Timestamp("2026-04-01")


def setup_prices(bars):
    bars = bars.drop_duplicates(["ticker", "bar_start"]).copy()
    bars["session"] = bars.bar_start.dt.normalize()
    minute = bars.bar_start.dt.hour * 60 + bars.bar_start.dt.minute
    bars = bars.loc[minute.isin([555, 615, 675, 735, 795, 855])].copy()
    bars["slot"] = (minute.loc[bars.index] - 555) // 60
    return bars.loc[bars[["open", "high", "low", "close"]].gt(0).all(axis=1) & bars.volume.ge(0)]


def main(data, output, stock_signals=False):
    bars = setup_prices(pd.read_csv(data, parse_dates=["bar_start"]))
    x, y, rows = hourly_examples(bars)
    train = rows.session.lt(START_VALIDATION)
    valid = rows.session.ge(START_VALIDATION) & rows.session.lt(START_TEST)
    test = rows.session.ge(START_TEST) & rows.session.lt(END_TEST)
    if not all(mask.any() for mask in (train, valid, test)):
        raise ValueError("Yahoo history does not cover the fixed train, validation and test windows")
    test_rows = rows.loc[test].copy()
    # Yahoo back-adjusts this stock before its 5:1 split. Restore nominal
    # quote units only for sizing and trading, leaving model features intact.
    pre_split = test_rows.ticker.eq("KOTAKBANK") & test_rows.session.lt("2026-01-14")
    test_rows.loc[pre_split, ["close", "next_open", "next_close"]] *= 5
    print(f"Training {train.sum():,}, validation {valid.sum():,}, test {test.sum():,}; "
          f"test {test_rows.session.min():%Y-%m-%d} to {test_rows.session.max():%Y-%m-%d}, "
          f"{test_rows.ticker.nunique()} stocks", flush=True)
    with threadpool_limits(limits=2):
        classical, training = train_classical((x[train], y[train]), (x[valid], y[valid]))
        neural, trials, transform = train_neural((x[train], y[train]), (x[valid], y[valid]))
        test_flat = x[test].reshape(test.sum(), -1)
        train_flat = x[train].reshape(train.sum(), -1)
        signals = {name: (model.predict_proba(test_flat)[:, 1], .5) for name, model in classical.items()}
        ann_wf = walk_models()["ANN 64–32 (walk-forward)"]
        ann_wf.fit(train_flat, y[train])
        signals["ANN 64-32 (scikit-learn)"] = (ann_wf.predict_proba(test_flat)[:, 1], .5)
        with torch.inference_mode():
            tx = transform(x[test])
            for name, model in neural.items():
                signals[name] = (torch.cat([model(part).sigmoid() for part in tx.split(2048)]).numpy(), .5)
        returns = (rows.next_close / rows.close - 1).loc[train] * 10_000
        for name, model in {
            "Ridge (return)": make_pipeline(StandardScaler(), Ridge(alpha=10)),
            "Random forest (return)": RandomForestRegressor(n_estimators=60, max_depth=7, min_samples_leaf=60,
                                                            n_jobs=3, random_state=SEED),
            "XGBoost (return)": XGBRegressor(n_estimators=120, max_depth=3, learning_rate=.04,
                                            objective="reg:absoluteerror", n_jobs=3, random_state=SEED),
        }.items():
            model.fit(train_flat, returns)
            signals[name] = (model.predict(test_flat) / 10_000, 0)
    signals["Cash / flat-price baseline"] = (np.zeros(len(test_rows)), 0)
    if stock_signals:
        target = output / "stock_simulation.csv.gz"
        output.mkdir(exist_ok=True, parents=True)
        replay = test_rows[["ticker", "session", "next_bar_start", "close", "next_open", "next_close"]].copy()
        for name, (scores, cutoff) in signals.items():
            replay[name] = np.where(scores > cutoff, scores, np.nan)
        temporary = target.with_suffix(".tmp")
        replay.to_csv(temporary, index=False, compression="gzip")
        temporary.replace(target)
        return
    summary, ledger, curves = [], [], []
    for name, (ranks, threshold) in signals.items():
        for cash in (1000, 2000):
            result, trades, path = paper_trade(test_rows, ranks, threshold, cash)
            summary.append({"strategy": name, **result})
            ledger.extend({"strategy": name, "starting_cash": cash, **trade} for trade in trades)
            curves.extend({"strategy": name, "starting_cash": cash, **point} for point in path)
            assert abs(result["gross_rupees"] - result["fees_rupees"] - result["slippage_rupees"]
                       - result["net_rupees"]) < 1e-7
    ledger = pd.DataFrame(ledger)
    if not ledger.empty:
        assert ledger.groupby(["strategy", "starting_cash", "session"]).size().max() <= DAILY_CAP
        assert ledger.ending_cash.ge(0).all()
        assert ledger.buy_with_fees_rupees.le(ledger.starting_cash).all()
    output.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(summary).to_csv(output / "results.csv", index=False)
    ledger.to_csv(output / "trades.csv", index=False)
    pd.DataFrame(curves).to_csv(output / "equity.csv", index=False)
    pd.DataFrame(training + trials).to_csv(output / "pretest_validation.csv", index=False)
    bars.groupby("ticker").bar_start.agg(["min", "max", "count"]).to_csv(output / "coverage.csv")
    print(pd.DataFrame(summary)[["strategy", "starting_cash", "ending_cash", "net_pct", "trades"]]
          .sort_values(["starting_cash", "net_pct"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stock-signals", action="store_true")
    args = parser.parse_args()
    main(args.data, args.output, args.stock_signals)
