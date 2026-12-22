"""Compare CPU-trained intraday policies on two historical price archives."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiment import hourly_examples
from paper_execution import SLIPPAGE, affordable, charges, paper_trade
from paper_forward import setup_prices
from technical_indicators import ORIGINAL_INDICATORS, technical_features

ROOT = Path(__file__).resolve().parent
BUDGETS = (1000, 2000)
CASH = "Cash / flat-price baseline"


def load_examples(path, hold_to_close=False, indicators=False, full_history=False):
    raw = pd.read_csv(path, parse_dates=["bar_start"])
    if not full_history:
        raw = raw.loc[raw.bar_start.between("2025-01-01", "2026-03-31 23:59:59")]
    else:
        raw = raw.loc[raw.bar_start.lt("2026-04-09")]
    bars = setup_prices(raw)
    features, direction, rows = hourly_examples(bars)
    if hold_to_close:
        final = bars.loc[bars.slot.eq(5)].set_index(["ticker", "session"])["close"]
        exits = pd.MultiIndex.from_frame(rows[["ticker", "session"]])
        close = final.reindex(exits).to_numpy()
        usable = np.isfinite(close)
        rows = rows.loc[usable].reset_index(drop=True)
        features = features[usable]
        direction = close[usable] > rows.close.to_numpy()
        rows["next_close"] = close[usable]
        rows["planned_exit"] = rows.session + pd.Timedelta(hours=15, minutes=15)
    pre_split = rows.ticker.eq("KOTAKBANK") & rows.session.lt("2026-01-14")
    unadjusted = bars.loc[bars.ticker.eq("KOTAKBANK") & bars.source.eq("kaggle.zip"), "bar_start"]
    pre_split &= ~rows.bar_start.isin(unadjusted)
    rows.loc[pre_split, ["close", "next_open", "next_close"]] *= 5
    x = features.reshape(len(rows), -1)
    # Include the quote relative to the budget to expose whole-share sizing.
    x = np.column_stack((x, np.log(rows.close)))
    if indicators:
        features = technical_features(bars, rows, expanded=indicators == "expanded")
        ready = features.notna().all(axis=1).to_numpy()
        return x[ready], direction[ready], rows.loc[ready], features.loc[ready]
    return x, direction, rows, None


def training_rewards(rows, cash):
    outcomes = []
    feasible = []
    filled = []
    for row in rows.itertuples(index=False):
        shares = affordable(cash, row.close * (1 + SLIPPAGE))
        buy = shares * row.next_open * (1 + SLIPPAGE)
        sell = shares * row.next_close * (1 - SLIPPAGE)
        paid = buy + charges(buy, False)
        executed = shares > 0 and paid <= cash
        feasible.append(shares > 0)
        filled.append(executed)
        outcomes.append((sell - paid - charges(sell, True)) * 10_000 / cash if executed else 0)
    return np.array(outcomes), np.array(feasible), np.array(filled)


def fitted_q(x_train, train, reward, feasible, filled, x_eval, evaluation):
    """Fit buy and skip values backward through each ticker's session."""
    train_hour = train.next_bar_start.dt.hour.to_numpy()
    eval_hour = evaluation.next_bar_start.dt.hour.to_numpy()
    next_row = train.groupby(["ticker", "session"]).shift(-1)["next_bar_start"].notna().to_numpy()
    following = np.flatnonzero(next_row) + 1
    values = np.zeros((len(train), 3))
    scores = pd.DataFrame(0., index=evaluation.index, columns=[1, 2])
    for hour in sorted(set(train_hour), reverse=True):
        group = train_hour == hour
        predict = eval_hour == hour
        continuation = np.zeros_like(values)
        continuation[next_row] = values[following]
        for slots in (1, 2):
            buy = group & feasible
            if not buy.any():
                values[group, slots] = continuation[group, slots]
                continue
            skip_model = make_pipeline(StandardScaler(), Ridge(alpha=20)).fit(
                x_train[group], continuation[group, slots])
            after_fill = 0 if "planned_exit" in train else continuation[:, slots - 1]
            buy_target = reward + np.where(filled, after_fill, continuation[:, slots])
            buy_model = make_pipeline(StandardScaler(), Ridge(alpha=20)).fit(x_train[buy], buy_target[buy])
            skip_value = skip_model.predict(x_train[group])
            buy_value = buy_model.predict(x_train[group])
            values[group, slots] = np.where(feasible[group], np.maximum(skip_value, buy_value), skip_value)
            if predict.any():
                scores.loc[predict, slots] = buy_model.predict(x_eval[predict]) - skip_model.predict(x_eval[predict])
    return scores


def policies(x, direction, rows, cash, advanced=False):
    train_mask = rows.session.lt("2025-10-01")
    train, evaluation = rows.loc[train_mask], rows.loc[~train_mask]
    x_train, x_eval = x[train_mask], x[~train_mask]
    reward, feasible, filled = training_rewards(train, cash)
    prior = make_pipeline(StandardScaler(), LogisticRegression()).fit(x_train, direction[train_mask])
    regression = make_pipeline(StandardScaler(), Ridge(alpha=20)).fit(x_train[feasible], reward[feasible])
    bandit = HistGradientBoostingRegressor(max_iter=85, max_leaf_nodes=7, min_samples_leaf=120,
                                         l2_regularization=3, random_state=42)
    bandit.fit(x_train[feasible], reward[feasible])
    # Binary DPO with a uniform frozen reference reduces to fitting the
    # buy-vs-cash preference logit. Break-even pairs are omitted.
    paired = feasible & (reward != 0)
    dpo = make_pipeline(StandardScaler(), LogisticRegression(C=.1)).fit(x_train[paired], reward[paired] > 0)
    static = {
        CASH: np.zeros(len(evaluation)),
        "Direction logistic": prior.decision_function(x_eval),
        "Net-return threshold": regression.predict(x_eval) - 2,
        "DPO-style buy or cash": dpo.decision_function(x_eval),
        "Contextual bandit": bandit.predict(x_eval),
    }
    scores = {name: pd.Series(rank, index=evaluation.index) for name, rank in static.items()}
    scores["Fitted Q (trade slots)"] = fitted_q(x_train, train, reward, feasible, filled, x_eval, evaluation)
    if "planned_exit" in evaluation:
        for hour in (12, 13):
            scores[f"{hour}:15 entry · Hold to close"] = evaluation.next_bar_start.dt.hour.eq(hour).astype(float)
    if advanced:
        from advanced_policies import fit_advanced

        for name, rank in fit_advanced(x_train, train, reward, filled, x_eval).items():
            scores[name] = pd.Series(rank, index=evaluation.index)
    return evaluation, scores


def run(output, hold_to_close=False, advanced=False, indicators=False, full_history=False):
    output.mkdir(exist_ok=True, parents=True)
    detail, classification, yahoo_scores, history = [], [], {}, {}
    for dataset, path in (
        ("Yahoo", ROOT.parent / "NIFTY50-Paper-Test" / "yahoo_hourly.csv.gz"),
        ("Project archive", ROOT / "hourly_ohlcv.csv.gz"),
    ):
        x, direction, rows, technical = load_examples(path, hold_to_close, indicators, full_history)
        if full_history:
            history[dataset] = (np.column_stack((x, technical)), rows)
            print(f"{dataset}: {len(rows):,} eligible rows from {rows.session.min():%Y-%m-%d} "
                  f"through {rows.session.max():%Y-%m-%d}", flush=True)
            replay = rows.session.lt("2026-04-01").to_numpy()
            x, direction, rows, technical = x[replay], direction[replay], rows.loc[replay], technical.loc[replay]
        labels = pd.Series(direction, index=rows.index)
        for cash in BUDGETS:
            evaluation, scores = policies(x, direction, rows, cash, advanced and technical is None)
            if technical is not None:
                variants = [("indicators", technical[ORIGINAL_INDICATORS])]
                if indicators == "expanded":
                    variants.append(("expanded indicators", technical))
                for suffix, inputs in variants:
                    train_advanced = advanced and (suffix == "expanded indicators" or indicators != "expanded")
                    _, enhanced = policies(np.column_stack((x, inputs)), direction, rows, cash, train_advanced)
                    scores.update({f"{name} + {suffix}": rank for name, rank in enhanced.items() if name != CASH})
            for split, subset in evaluation.groupby(np.where(evaluation.session.lt("2026-01-01"),
                                                            "Validation", "Later replay")):
                if cash == BUDGETS[0]:
                    truth = labels.loc[subset.index]
                    for name, rank in scores.items():
                        if name.startswith("Direction logistic"):
                            values = rank.loc[subset.index]
                            classification.append({"dataset": dataset, "split": split, "strategy": name,
                                                   "accuracy": accuracy_score(truth, values.gt(0)),
                                                   "balanced_accuracy": balanced_accuracy_score(truth, values.gt(0)),
                                                   "roc_auc": roc_auc_score(truth, values)})
                for ticker, stock in subset.groupby("ticker"):
                    for name, rank in scores.items():
                        result, _, _ = paper_trade(stock, rank.loc[stock.index], 0, cash,
                                                   require_daily_attempt=name != CASH)
                        detail.append({"dataset": dataset, "split": split, "strategy": name,
                                       "ticker": ticker, **result})
            if dataset == "Yahoo":
                yahoo_scores[cash] = (evaluation.loc[evaluation.session.ge("2026-01-01")], scores)
            print(f"{dataset}, ₹{cash}: evaluated {evaluation.ticker.nunique()} stocks", flush=True)
    accounts = pd.DataFrame(detail)
    summary = accounts.groupby(["split", "dataset", "starting_cash", "strategy"], as_index=False).agg(
        mean_net_pct=("net_pct", "mean"), mean_drawdown_pct=("max_daily_close_drawdown_pct", "mean"),
        trades=("trades", "sum"), winning_trades=("winning_trades", "sum"), stocks=("ticker", "nunique"))
    validated = summary.loc[summary.split.eq("Validation")].groupby("strategy").mean_net_pct.mean()
    winner = validated.drop(CASH).idxmax()
    selected = winner
    accounts.to_csv(output / "stock_results.csv", index=False)
    summary.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(classification).to_csv(output / "direction_scores.csv", index=False)
    selection = {
        "validation_winner": winner, "selected": selected, "validation_net_pct": validated.to_dict(),
        "promotion_rule": "Highest average validation return among active policies.",
        "require_daily_attempt": True,
        "hold_to_close": hold_to_close,
    }
    if selected != CASH:
        for cash, (evaluation, scores) in yahoo_scores.items():
            columns = ["ticker", "session", "next_bar_start", "close", "next_open", "next_close"]
            if hold_to_close:
                columns.append("planned_exit")
            replay = evaluation[columns].copy()
            rank = scores[selected].loc[evaluation.index]
            for slots in (1, 2):
                replay[f"score_{slots}"] = rank[slots] if isinstance(rank, pd.DataFrame) else rank
            replay.to_csv(output / f"selected_{cash}.csv.gz", index=False)
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Validation winner: {winner}. Retained: {selected}.", flush=True)
    if full_history:
        from advanced_policies import fit_advanced

        reinforcement = [f"{name} + expanded indicators" for name in ("PPO", "A2C", "SAC")]
        refit = validated.loc[reinforcement].idxmax().split(" + ")[0]
        coverage = []
        for dataset, (features, rows) in history.items():
            for cash in BUDGETS:
                rewards, _, filled = training_rewards(rows, cash)
                filename = f"{dataset.lower().replace(' ', '_')}_{cash}_{refit.lower()}"
                episodes, steps = fit_advanced(features, rows, rewards, filled, refit=refit,
                                               model_path=output / filename)
                coverage.append({"dataset": dataset, "budget": cash, "method": refit,
                                 "first_date": str(rows.session.min().date()),
                                 "last_date": str(rows.session.max().date()), "eligible_rows": len(rows),
                                 "stock_days_covered": episodes, "training_steps": steps})
                print(f"Full-data {refit} refit saved for {dataset}, ₹{cash}.", flush=True)
        pd.DataFrame(coverage).to_csv(output / "refit_coverage.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "policy_comparison")
    parser.add_argument("--hold-to-close", action="store_true")
    parser.add_argument("--advanced-rl", action="store_true")
    parser.add_argument("--technical-indicators", action="store_true")
    parser.add_argument("--expanded-indicators", action="store_true")
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()
    if args.advanced_rl and not args.hold_to_close:
        parser.error("--advanced-rl uses single-position episodes and requires --hold-to-close")
    if args.full_history and not (args.advanced_rl and args.expanded_indicators):
        parser.error("--full-history requires --advanced-rl and --expanded-indicators")
    with threadpool_limits(limits=2):
        indicators = "expanded" if args.expanded_indicators else args.technical_indicators
        run(args.output, args.hold_to_close, args.advanced_rl, indicators, args.full_history)
