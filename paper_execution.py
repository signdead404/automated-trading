"""Intraday paper execution shared by training and the desktop simulator."""

from itertools import groupby
from operator import attrgetter

import numpy as np
import pandas as pd

SLIPPAGE = 0.0005
DAILY_CAP = 2


def charges(turnover, selling):
    brokerage = min(20.0, turnover * .0003)
    exchange = turnover * .0000307
    sebi = turnover * .000001
    gst = .18 * (brokerage + exchange + sebi)
    stt = turnover * .00025 if selling else 0.0
    stamp = turnover * .00003 if not selling else 0.0
    return brokerage + exchange + sebi + gst + stt + stamp


def affordable(cash, unit_price):
    quantity = int(cash // unit_price)
    while quantity > 0 and quantity * unit_price + charges(quantity * unit_price, False) > cash:
        quantity -= 1
    return quantity


def paper_trade(rows, ranks, threshold, starting_cash, require_daily_attempt=False, max_trades=DAILY_CAP):
    cash = float(starting_cash)
    trades, curve = [], []
    slot_scores = isinstance(ranks, pd.DataFrame)
    ordered = rows.assign(signal=ranks[max_trades] if slot_scores else ranks)
    if slot_scores:
        for slots in range(1, DAILY_CAP + 1):
            ordered[f"score_{slots}"] = ranks[slots]
    ordered = ordered.sort_values(["next_bar_start", "signal", "ticker"], ascending=[True, False, True])
    for session, day in groupby(ordered.itertuples(index=False), key=attrgetter("session")):
        completed = 0
        for entry, candidates in groupby(day, key=attrgetter("next_bar_start")):
            if completed >= max_trades:
                break
            score = attrgetter(f"score_{max_trades - completed}" if slot_scores else "signal")
            # At the final scheduled entry, attempt a trade if the account has
            # stayed in cash all day. The fill still obeys the opening budget.
            final_attempt = require_daily_attempt and completed == 0 and (entry.hour, entry.minute) == (14, 15)
            if final_attempt:
                candidates = sorted(candidates, key=lambda row: (
                    -score(row) if np.isfinite(score(row)) else np.inf, row.ticker))
            elif slot_scores:
                candidates = sorted((row for row in candidates if score(row) > threshold),
                                    key=lambda row: (-score(row), row.ticker))
            for row in candidates:
                signal = score(row)
                if not final_attempt and not signal > threshold:
                    break
                # Ranking and order size use only the completed feature candle.
                budget = min(cash, starting_cash)
                quantity = affordable(budget, row.close * (1 + SLIPPAGE))
                if not quantity:
                    continue
                buy = row.next_open * (1 + SLIPPAGE)
                debit = quantity * buy + charges(quantity * buy, False)
                if debit > budget:
                    break  # Do not pick another stock using contemporaneous opening prices.
                sell = row.next_close * (1 - SLIPPAGE)
                fees = charges(quantity * buy, False) + charges(quantity * sell, True)
                net = quantity * (sell - buy) - fees
                gross = quantity * (row.next_close - row.next_open)
                cash += net
                completed += 1
                trades.append({"session": session, "entry_ist": entry, "exit_ist": entry + pd.Timedelta(hours=1),
                               "ticker": row.ticker, "quantity": quantity, "signal": signal,
                               "buy": buy, "sell": sell, "buy_with_fees_rupees": debit,
                               "gross_rupees": gross, "fees_rupees": fees,
                               "slippage_rupees": gross - quantity * (sell - buy),
                               "net_rupees": net, "ending_cash": cash})
                if hasattr(row, "planned_exit"):
                    trades[-1]["exit_ist"] = row.planned_exit
                break
            if completed and hasattr(ordered, "planned_exit"):
                break
        curve.append({"session": session, "ending_cash": cash, "completed_trades": completed})
    equity = pd.Series([starting_cash] + [row["ending_cash"] for row in curve])
    outcomes = np.asarray([row["net_rupees"] for row in trades])
    result = {"starting_cash": starting_cash, "ending_cash": cash, "net_rupees": cash - starting_cash,
              "net_pct": 100 * (cash / starting_cash - 1), "trades": len(trades), "sessions": len(curve),
              "winning_trades": int((outcomes > 0).sum()),
              "max_daily_close_drawdown_pct": (100 * (equity / equity.cummax() - 1)).min()}
    for key in ("gross_rupees", "fees_rupees", "slippage_rupees"):
        result[key] = sum(row[key] for row in trades)
    return result, trades, curve
