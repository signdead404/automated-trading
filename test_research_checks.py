"""Unit tests for session inputs and retrospective evaluation."""

import unittest

import numpy as np
import pandas as pd

from experiment import hourly_examples
from next_session import FEATURES, price_features
from research_checks import binary_gain, hourly_backtest, session_coverage, walk_forward_splits


def fixture(days=35):
    rows = []
    for index, day in enumerate(pd.bdate_range("2024-09-02", periods=days)):
        for slot in range(6):
            opening = 100 + index * 0.4 + slot
            rows.append({
                "ticker": "TEST", "session": day, "slot": slot,
                "bar_start": day + pd.Timedelta(minutes=555 + 60 * slot),
                "open": opening, "high": opening + 1, "low": opening - 1,
                "close": opening + 0.3, "volume": 1000 + index * 100 + slot,
                "source": "older" if index < 15 else "newer",
            })
    return pd.DataFrame(rows)


class ResearchChecks(unittest.TestCase):
    def test_session_requires_exact_distinct_expected_bars(self):
        bars = fixture(2)
        bars.loc[11, "bar_start"] = bars.loc[10, "bar_start"]
        self.assertEqual(session_coverage(bars).tolist(), [True, False])

    def test_hourly_features_ignore_future_bars_and_source_joins(self):
        bars = fixture()
        x, y, rows = hourly_examples(bars)
        first_new = bars.loc[bars.source.eq("newer"), "session"].min()
        self.assertFalse(rows.session.isin(pd.bdate_range(first_new, periods=5)).any())
        changed = bars.copy()
        timestamp = rows.bar_start.iloc[-4] + pd.Timedelta(hours=1)
        changed.loc[changed.bar_start.ge(timestamp), ["open", "high", "low", "close"]] *= 1.5
        updated, _, after = hourly_examples(changed)
        mask = rows.bar_start.lt(timestamp)
        new_mask = after.bar_start.lt(timestamp)
        np.testing.assert_array_equal(rows.loc[mask, "bar_start"], after.loc[new_mask, "bar_start"])
        np.testing.assert_allclose(x[mask], updated[new_mask])
        self.assertEqual(y.size, len(rows))

    def test_daily_features_do_not_use_later_close_or_volume(self):
        bars = fixture()
        source = bars.groupby(["ticker", "session"], as_index=False).agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), volume=("volume", "sum")
        ).rename(columns={"session": "date"})
        cutoff = source.date.iloc[-2]
        original = price_features(source)
        changed = source.copy()
        changed.loc[changed.date.gt(cutoff), ["close", "volume"]] *= 2
        revised = price_features(changed)
        expected = original.loc[original.date.le(cutoff), FEATURES]
        self.assertFalse(expected.empty)
        np.testing.assert_allclose(expected, revised.loc[revised.date.le(cutoff), FEATURES])

    def test_walk_forward_purges_labels_and_keeps_timestamps_together(self):
        decisions = pd.date_range("2024-10-01", "2025-04-02", freq="D").repeat(2)
        labels = decisions + pd.Timedelta(days=1)
        start, fit, calibrate, evaluate = next(walk_forward_splits(labels, decisions, minimum_year=2025))
        self.assertTrue((labels[fit] < pd.Timestamp("2024-12-01")).all())
        self.assertTrue((labels[calibrate] < start).all())
        self.assertTrue((decisions[evaluate] >= start).all())
        self.assertTrue((labels[evaluate] < pd.Timestamp("2025-04-01")).all())
        for mask in (fit, calibrate, evaluate):
            np.testing.assert_array_equal(mask[::2], mask[1::2])
        self.assertEqual(start.month, 1)

    def test_paired_bootstrap_uses_same_dates_for_both_models(self):
        timestamps = pd.date_range("2026-01-01", periods=15).repeat(2)
        actual = np.tile([0, 1], 15)
        no_edge = binary_gain(actual, np.ones(30), np.ones(30), timestamps, draws=50)
        self.assertEqual((no_edge["gain"], no_edge["lower"], no_edge["upper"]), (0, 0, 0))
        perfect = binary_gain(actual, actual, np.ones(30), timestamps, draws=50)
        self.assertEqual((perfect["gain"], perfect["lower"], perfect["upper"]), (0.5, 0.5, 0.5))

    def test_backtest_cost_and_cash_allocation(self):
        time = pd.to_datetime(["2026-01-01 11:15", "2026-01-01 11:15"])
        result = hourly_backtest(time, [100, 100], [102, 103], [True, False], 10)
        self.assertAlmostEqual(result["gross_return"], 0.01)
        self.assertAlmostEqual(result["net_return"], 0.0095)
        self.assertEqual(result["trades"], 1)
        cash = hourly_backtest(time, [100, 100], [102, 103], [False, False], 10)
        self.assertEqual(cash["net_return"], 0)
        with self.assertRaises(ValueError):
            hourly_backtest(time, [100, 100], [102, 103], [True, False], -1)


if __name__ == "__main__":
    unittest.main()
