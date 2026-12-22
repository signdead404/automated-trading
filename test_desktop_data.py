import unittest

import pandas as pd

from chart_data import chart_series
from diagnostics_data import confusion, weekly_results


class ChartSelectionTests(unittest.TestCase):
    def setUp(self):
        sessions = pd.bdate_range("2026-03-02", periods=25)
        self.completeness = pd.Series([True] * 24 + [False], index=sessions)
        self.bars = pd.DataFrame(
            [{"ticker": "TEST", "bar_start": date + pd.Timedelta(hours=hour, minutes=15),
              "open": 100 + i, "high": 102 + i, "low": 99 + i, "close": 101 + i, "volume": 1000}
             for i, date in enumerate(sessions) for hour in range(9, 15 if i < 24 else 12)]
        )

    def test_presets_preserve_indicator_warmup_and_skip_partial_end(self):
        selected, partial, _, _ = chart_series(self.bars, self.completeness, "Session", "SMA 20", "10 sessions")
        self.assertEqual(len(selected), 10)
        self.assertEqual(partial, 0)
        self.assertEqual(selected.bar_start.iloc[-1], self.completeness.index[-2])
        self.assertEqual(selected.indicator.iloc[-1], 114.5)
        self.assertEqual(selected.volume.iloc[-1], 6000)

    def test_custom_dates_include_partial_and_reject_empty_ranges(self):
        date = self.completeness.index[-1].strftime("%Y-%m-%d")
        selected, partial, _, _ = chart_series(self.bars, self.completeness, "1h", "None",
                                                "Custom dates", date, date)
        self.assertEqual(len(selected), 3)
        self.assertEqual(partial, 1)
        with self.assertRaisesRegex(ValueError, "No bars"):
            chart_series(self.bars, self.completeness, "1h", "None", "Custom dates", "2000-01-01", "2000-01-01")


class DiagnosticsTests(unittest.TestCase):
    def test_weekly_counts_and_balanced_accuracy(self):
        rows = pd.DataFrame({"ticker": ["TEST"] * 4, "bar_start": pd.date_range("2026-01-05", periods=4),
                             "model": ["KNN"] * 4, "actual_up": [0, 0, 1, 1],
                             "predicted_up": [False, False, True, False]})
        self.assertEqual(confusion(rows), (.75, 2, 0, 1, 1))
        counts, scores = weekly_results(pd.concat([rows, rows.assign(model="Always up", predicted_up=True)]))
        self.assertEqual(counts.tolist(), [4])
        self.assertEqual(scores, {"KNN": {pd.Timestamp("2026-01-05"): .75}})
