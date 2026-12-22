import unittest

import numpy as np
import pandas as pd

from paper_forward import affordable, charges, paper_trade


class PaperTradingTests(unittest.TestCase):
    def test_buy_reserves_fees_and_sell_tax_applies(self):
        self.assertEqual(affordable(1000, 500), 1)
        self.assertGreater(charges(1000, True), charges(1000, False))

    def test_two_sequential_round_trips_and_all_costs_are_reconciled(self):
        times = pd.date_range("2026-01-01 12:15", periods=3, freq="h")
        rows = pd.DataFrame({"ticker": "DEMO", "session": times.normalize(), "next_bar_start": times,
                             "close": 99., "next_open": 99., "next_close": 101.})
        result, trades, daily = paper_trade(rows, np.full(3, .6), .5, 1000)
        self.assertEqual(len(trades), 2)
        self.assertEqual(daily[0]["completed_trades"], 2)
        self.assertTrue(all(row["buy_with_fees_rupees"] <= 1000 for row in trades))
        self.assertAlmostEqual(result["gross_rupees"] - result["fees_rupees"] - result["slippage_rupees"],
                               result["net_rupees"])

    def test_opening_gap_cancels_the_order_without_looking_for_better_fills(self):
        when = pd.Timestamp("2026-01-01 12:15:00")
        rows = pd.DataFrame({"ticker": ["FIRST", "SECOND"], "session": when.normalize(),
                             "next_bar_start": when, "close": [99., 99.],
                             "next_open": [200., 99.], "next_close": [201., 101.]})
        result, trades, _ = paper_trade(rows, np.array([.7, .6]), .5, 1000)
        self.assertEqual(trades, [])
        self.assertEqual(result["ending_cash"], 1000)
