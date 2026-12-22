"""Read the saved direction and price results without fitting any models."""

import numpy as np
import pandas as pd


def confusion(rows):
    actual = rows["actual_up"].astype(bool)
    predicted = rows["predicted_up"]
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tp = int((actual & predicted).sum())
    balanced = (tn / (tn + fp) + tp / (tp + fn)) / 2 if (tn + fp) and (tp + fn) else np.nan
    return balanced, tn, fp, fn, tp


def weekly_results(predictions):
    weekly = predictions.assign(week=predictions["bar_start"].dt.to_period("W-SUN").dt.start_time)
    counts = weekly.drop_duplicates(["ticker", "bar_start"]).groupby("week").size()
    scores = {
        model: {week: confusion(group)[0] for week, group in rows.groupby("week")}
        for model, rows in weekly.groupby("model") if model != "Always up"
    }
    return counts, scores


def probability_quality(predictions):
    forecasts = predictions.loc[predictions["model"].ne("Always up")].assign(
        week=lambda rows: rows["bar_start"].dt.to_period("W-SUN"),
        band=lambda rows: np.minimum((rows["probability_up"] * 10).astype(int), 9),
    )
    weeks = sorted(forecasts["week"].unique())
    if not weeks:
        return {}, 0
    draws = np.random.default_rng(42).integers(0, len(weeks), size=(2000, len(weeks)))
    quality = {}
    for model, rows in forecasts.groupby("model"):
        bins = rows.groupby("band").agg(predicted=("probability_up", "mean"),
                                        observed=("actual_up", "mean"), count=("actual_up", "size"))
        brier = ((rows["probability_up"] - rows["actual_up"]) ** 2).mean()
        correct = rows["predicted_up"].eq(rows["actual_up"])
        cells = (rows.assign(correct=correct).groupby(["week", "actual_up"])["correct"]
                 .agg(hits="sum", total="size").unstack(fill_value=0).reindex(weeks, fill_value=0))
        hits = cells["hits"].reindex(columns=[0, 1], fill_value=0).to_numpy()
        totals = cells["total"].reindex(columns=[0, 1], fill_value=0).to_numpy()
        sampled_totals = totals[draws].sum(axis=1)
        valid = (sampled_totals > 0).all(axis=1)
        interval = None
        if valid.any():
            values = hits[draws[valid]].sum(axis=1) / sampled_totals[valid]
            interval = np.quantile(100 * (values.mean(axis=1) - 0.5), [0.025, 0.975])
        quality[model] = (bins, brier, 100 * (confusion(rows)[0] - 0.5), interval)
    return quality, len(weeks)


def read_direction(path):
    rows = pd.read_csv(path, parse_dates=["bar_start", "next_bar_start"])
    return rows.assign(session=rows["bar_start"].dt.strftime("%Y-%m-%d"))


def read_price(path):
    return (pd.read_csv(path, parse_dates=["bar_start", "next_bar_start"])
            .set_index(["ticker", "bar_start"]).sort_index())
