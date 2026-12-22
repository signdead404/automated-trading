"""Causal hourly indicators for the policy experiments."""

import numpy as np
import pandas as pd

from research_checks import source_segments


ORIGINAL_INDICATORS = ["rsi_14", "macd", "macd_histogram", "sma_20_gap", "ema_50_gap", "atr_14", "vwap_gap"]


def technical_features(bars, examples, expanded=False):
    bars = bars.sort_values(["ticker", "bar_start"]).reset_index(drop=True)
    segments = source_segments(bars.ticker, bars.session, bars.open, bars.close, bars.get("source"))
    parts = []
    for _, stock in bars.groupby([bars.ticker, segments], sort=False):
        close = stock.close
        change = close.diff()
        gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        loss = (-change).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        rsi = gain.div(gain + loss).mask((gain + loss).eq(0), .5)
        fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
        slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
        macd = fast - slow
        signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
        previous = close.shift()
        true_range = pd.concat([stock.high - stock.low, (stock.high - previous).abs(),
                                (stock.low - previous).abs()], axis=1).max(axis=1)
        atr = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        typical = (stock.high + stock.low + close) / 3
        volume = stock.volume.groupby(stock.session).cumsum()
        vwap = (typical * stock.volume).groupby(stock.session).cumsum().div(volume.where(volume.gt(0)))
        indicators = pd.DataFrame({
            "ticker": stock.ticker, "bar_start": stock.bar_start, "rsi_14": rsi,
            "macd": macd / close, "macd_histogram": (macd - signal) / close,
            "sma_20_gap": close / close.rolling(20).mean() - 1,
            "ema_50_gap": close / close.ewm(span=50, adjust=False, min_periods=50).mean() - 1,
            "atr_14": atr / close, "vwap_gap": close / vwap - 1,
        })
        if expanded:
            mean = close.rolling(20).mean()
            deviation = close.rolling(20).std()
            high = stock.high.rolling(14).max()
            low = stock.low.rolling(14).min()
            turnover = np.log1p(stock.volume)
            average_turnover = turnover.rolling(20).mean()
            turnover_deviation = turnover.rolling(20).std()
            ema_9 = close.ewm(span=9, adjust=False, min_periods=9).mean()
            ema_21 = close.ewm(span=21, adjust=False, min_periods=21).mean()
            indicators["ema_9_21_spread"] = ema_9 / ema_21 - 1
            indicators["sma_20_slope"] = mean.pct_change(5, fill_method=None)
            indicators["bollinger_position"] = ((close - mean) / deviation).mask(deviation.eq(0), 0)
            indicators["stochastic_14"] = ((close - low) / (high - low)).mask(high.eq(low), .5)
            indicators["roc_6"] = close.pct_change(6, fill_method=None)
            indicators["roc_24"] = close.pct_change(24, fill_method=None)
            indicators["volume_z_20"] = ((turnover - average_turnover) / turnover_deviation).mask(
                turnover_deviation.eq(0), 0)
        parts.append(indicators)
    indicators = pd.concat(parts)
    if expanded:
        market_move = indicators.groupby("bar_start").roc_6.transform("median")
        indicators["universe_relative_roc"] = indicators.roc_6 - market_move
    joined = examples[["ticker", "bar_start"]].merge(indicators, on=["ticker", "bar_start"],
                                                     how="left", validate="one_to_one")
    return joined.drop(columns=["ticker", "bar_start"]).replace([np.inf, -np.inf], np.nan)
