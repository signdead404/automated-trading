"""Shared session and timestamp rules for the desktop research app."""

import numpy as np
import pandas as pd


EXPECTED_HOURS = frozenset({555, 615, 675, 735, 795, 855})
EVENTS = {
    "HDFCBANK": ("2025-08-26", "2025-08-27"),
    "NESTLEIND": ("2025-08-08",),
    "KOTAKBANK": ("2026-01-14",),
    "TMPV": ("2025-10-14", "2025-10-24"),
}


def session_coverage(bars):
    stamps = bars["bar_start"]
    clean = stamps.dt.second.eq(0) & stamps.dt.microsecond.eq(0) & stamps.dt.nanosecond.eq(0)
    slots = (stamps.dt.hour * 60 + stamps.dt.minute).where(clean, -1)
    return (
        bars.assign(session=stamps.dt.normalize(), minute=slots)
        .groupby(["session", "ticker"])["minute"]
        .agg(lambda values: len(values) == len(EXPECTED_HOURS) and set(values) == EXPECTED_HOURS)
        .rename("complete")
    )


def event_mask(tickers, sessions):
    mask = pd.Series(False, index=tickers.index)
    for ticker, dates in EVENTS.items():
        mask |= tickers.eq(ticker) & sessions.isin(pd.to_datetime(list(dates)))
    return mask


def source_segments(tickers, sessions, opens, closes, source=None):
    previous_close = closes.groupby(tickers, sort=False).shift()
    previous_session = sessions.groupby(tickers, sort=False).shift()
    overnight_gap = ((opens / previous_close - 1).abs().ge(0.30) & sessions.ne(previous_session))
    action = event_mask(tickers, sessions)
    first_in_session = sessions.ne(previous_session)
    previous_action = action.groupby(tickers, sort=False).shift(fill_value=False)
    split = overnight_gap | ((action | previous_action) & first_in_session) | previous_close.isna()
    if source is not None:
        split |= source.ne(source.groupby(tickers, sort=False).shift())
    return split.groupby(tickers, sort=False).cumsum()


def walk_forward_splits(label_times, decision_times, minimum_year=2023):
    """Use expanding fits, a separate calibration month and forward quarter tests."""
    decisions = pd.DatetimeIndex(decision_times)
    labels = pd.DatetimeIndex(label_times)
    if len(decisions) != len(labels) or decisions.hasnans or labels.hasnans or (labels < decisions).any():
        raise ValueError("Each decision must have a matching label time at or after it")
    first = pd.Timestamp(year=minimum_year, month=1, day=1)
    for start in pd.date_range(first, decisions.max(), freq="QS"):
        end = start + pd.DateOffset(months=3)
        calibration_start = start - pd.DateOffset(months=1)
        calibration = (decisions >= calibration_start) & (labels < start)
        fit = labels < calibration_start
        test = (decisions >= start) & (labels < end)
        if all(mask.any() for mask in (fit, calibration, test)):
            yield start, fit, calibration, test


def binary_gain(actual, model, baseline, timestamps, block_size=5, draws=2000, seed=42):
    """Paired moving blocks of trading dates, preserving all tickers per date."""
    actual = np.asarray(actual, dtype=int)
    scores = pd.DataFrame({
        "day": pd.DatetimeIndex(timestamps).normalize(),
        "actual": actual,
        "gain": (np.asarray(model, dtype=int) == actual).astype(int)
        - (np.asarray(baseline, dtype=int) == actual).astype(int),
    })
    totals = scores.groupby(["day", "actual"])["gain"].agg(["sum", "size"]).unstack(fill_value=0)
    gains = totals["sum"].reindex(columns=[0, 1], fill_value=0).to_numpy()
    counts = totals["size"].reindex(columns=[0, 1], fill_value=0).to_numpy()
    days = len(counts)
    if days < 2 * block_size or (counts.sum(axis=0) == 0).any():
        return None
    rng = np.random.default_rng(seed)
    blocks_per_sample = (days + block_size - 1) // block_size
    starts = rng.integers(0, days - block_size + 1, size=(draws, blocks_per_sample, 1))
    indices = (starts + np.arange(block_size)).reshape(draws, -1)[:, :days]
    sampled_counts = counts[indices].sum(axis=1)
    valid = (sampled_counts > 0).all(axis=1)
    if not valid.any():
        return None
    gain = (gains[indices[valid]].sum(axis=1) / sampled_counts[valid]).mean(axis=1)
    point = float((gains.sum(axis=0) / counts.sum(axis=0)).mean())
    lower, upper = np.quantile(gain, [0.025, 0.975])
    return {"gain": point, "lower": float(lower), "upper": float(upper), "sessions": days}


def hourly_backtest(timestamps, next_open, next_close, signals, cost_bps):
    """Equal weight per eligible ticker, with unallocated capital held in cash."""
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("Round-trip cost must be finite and nonnegative")
    entry, exit_price = np.asarray(next_open), np.asarray(next_close)
    if not np.isfinite(entry).all() or not np.isfinite(exit_price).all() or (entry <= 0).any():
        raise ValueError("Backtest prices must be finite and entry prices positive")
    signals = np.asarray(signals, dtype=bool)
    rows = pd.DataFrame({
        "entry": pd.to_datetime(timestamps),
        "gross": np.where(signals, exit_price / entry - 1, 0.0),
        "trade": signals,
    })
    rows["net"] = rows["gross"] - rows["trade"] * cost_bps / 10_000
    timeline = rows.groupby("entry", sort=True)[["gross", "net"]].mean()
    gross_equity = (1 + timeline["gross"]).cumprod()
    net_equity = (1 + timeline["net"]).cumprod()
    peaks = net_equity.cummax().clip(lower=1)
    return {"gross_return": float(gross_equity.iloc[-1] - 1) if len(timeline) else 0.0,
            "net_return": float(net_equity.iloc[-1] - 1) if len(timeline) else 0.0,
            "max_drawdown": float((net_equity / peaks - 1).min()) if len(timeline) else 0.0,
            "trades": int(signals.sum()), "cost_bps": cost_bps}
