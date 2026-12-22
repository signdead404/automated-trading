"""Read saved walk-forward results and summarize the existing predictions by fold."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from research_checks import walk_forward_splits


KEYS = ["ticker", "next_bar_start"]


def single_class(up, total):
    if total and up == 0:
        return "Down/flat only"
    if total and up == total:
        return "Up only"
    return None


def probability_summary(values):
    if values is None or values.empty or values.isna().any():
        return None
    return {"min": float(values.min()), "median": float(values.median()), "max": float(values.max())}


def fold_dates(path, predictions):
    # Training timestamps were not persisted. Recreate the same sample and split
    # masks, and check the reconstructed test identities against the saved run.
    from experiment import SEED, hourly_examples

    bars = pd.read_csv(path, parse_dates=["bar_start"])
    bars["session"] = bars["bar_start"].dt.normalize()
    bars["slot"] = (bars["bar_start"].dt.hour * 60 + bars["bar_start"].dt.minute - 555) // 60
    _, _, samples = hourly_examples(bars)
    decisions = samples["next_bar_start"]
    ranges = {}
    for start, fit, cal, test in walk_forward_splits(decisions + pd.Timedelta(hours=1), decisions):
        key = str(start.date())
        batch = predictions.loc[predictions["fold"].eq(key), KEYS].drop_duplicates()
        expected = samples.loc[test, KEYS]
        if batch.empty or set(batch.itertuples(index=False, name=None)) != set(
            expected.itertuples(index=False, name=None)
        ):
            continue
        fit_indices = np.flatnonzero(fit)
        knn_indices = (np.random.default_rng(SEED).choice(fit_indices, size=30_000, replace=False)
                       if len(fit_indices) > 30_000 else fit_indices)

        def span(rows):
            dates = decisions.iloc[rows]
            return f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}"

        ranges[key] = {"fit": span(fit_indices), "knn": span(knn_indices),
                       "calibration": span(np.flatnonzero(cal))}
    return ranges


def read_walk_forward(root):
    summary_path = root / "walk_forward_summary.json"
    study = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    path = root / "walk_forward_predictions.csv.gz"
    if not path.is_file():
        return study, {}
    fields = {*KEYS, "fold", "model", "actual_up", "raw", "probability_up"}
    predictions = pd.read_csv(path, parse_dates=["next_bar_start"], usecols=lambda column: column in fields)
    try:
        dates = fold_dates(root / "hourly_ohlcv.csv.gz", predictions)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError):
        dates = {}
    folds = {}
    for key, batch in predictions.groupby("fold"):
        test = batch["next_bar_start"]
        item = {**dates.get(key, {}), "test": f"{test.min():%Y-%m-%d} to {test.max():%Y-%m-%d}",
                "direction": []}
        for model, rows in batch.groupby("model"):
            actual = rows["actual_up"]
            predicted_up = rows["probability_up"] > 0.5
            score, baseline = None, None
            if actual.nunique() == 2:
                score = balanced_accuracy_score(actual, predicted_up)
                baseline = balanced_accuracy_score(actual, np.ones(len(rows), dtype=int))
            up_count = int(predicted_up.sum())
            item["direction"].append({
                "model": model, "score": score, "baseline": baseline, "up_count": up_count, "examples": len(rows),
                "single_class": single_class(up_count, len(rows)),
                "raw_probability": probability_summary(rows.get("raw")),
                "calibrated_probability": probability_summary(rows["probability_up"]),
            })
        folds[key] = item
    return study, folds
