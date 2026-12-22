"""Run the fixed exploratory calibration comparison without changing production artifacts."""

import argparse
from pathlib import Path
from warnings import filterwarnings

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss
from threadpoolctl import threadpool_limits

from experiment import ROOT, SEED, hourly_examples
from research_checks import binary_gain, hourly_backtest, walk_forward_splits
from walk_forward import calibration_input, models
from walk_forward_view import single_class

COSTS = (5, 10, 20)
CURRENT = "Current sigmoid"
RAW = "Raw probabilities"
CONSTRAINED = "Non-negative sigmoid"


def constrained_sigmoid(calibrator, actual, raw):
    slope = float(calibrator.coef_[0, 0])
    if slope >= 0:
        return calibrator.predict_proba(calibration_input(raw))[:, 1], slope, float(calibrator.intercept_[0])
    # The logistic objective is convex, so an infeasible unconstrained optimum
    # puts the constrained optimum at zero. The unpenalized intercept then
    # matches the calibration-month class prior.
    intercept = float(logit(np.mean(actual)))
    return expit(np.full(len(raw), intercept)), 0.0, intercept


def evaluate(batch, probabilities, slope, intercept):
    actual = batch["actual_up"].to_numpy()
    estimates = probabilities > .5
    baseline = np.ones(len(batch), dtype=bool)
    timestamps = batch["next_bar_start"]
    balanced = balanced_accuracy_score(actual, estimates)
    base_accuracy = balanced_accuracy_score(actual, baseline)
    interval = binary_gain(actual, estimates, baseline, timestamps)
    result = {
        "examples": len(batch),
        "sessions": timestamps.dt.normalize().nunique(),
        "brier": brier_score_loss(actual, probabilities),
        "balanced_accuracy": balanced,
        "baseline_balanced_accuracy": base_accuracy,
        "gain_pp": 100 * (balanced - base_accuracy),
        "ci_low_pp": 100 * interval["lower"] if interval is not None else None,
        "ci_high_pp": 100 * interval["upper"] if interval is not None else None,
        "predicted_up_share": estimates.mean(),
        "single_class": single_class(int(estimates.sum()), len(estimates)) or "Both classes",
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "actual_up": int(actual.sum()),
        "actual_down_flat": int((actual == 0).sum()),
        "true_up": int((estimates & (actual == 1)).sum()),
        "false_up": int((estimates & (actual == 0)).sum()),
        "probability_min": probabilities.min(),
        "probability_max": probabilities.max(),
    }
    for cost in COSTS:
        backtest = hourly_backtest(timestamps, batch["next_open"], batch["next_close"], estimates, cost)
        result[f"net_return_{cost}_bp"] = backtest["net_return"]
    return result


def verify_saved(reference, batch, raw, calibrated):
    if len(reference) != len(batch):
        raise ValueError("Saved and reproduced test sizes differ")
    for field in ("ticker", "next_bar_start", "actual_up"):
        np.testing.assert_array_equal(reference[field].to_numpy(), batch[field].to_numpy())
    for field, values in (("raw", raw), ("probability_up", calibrated)):
        # The original CSV stores some float32 predictions at round-trip precision.
        np.testing.assert_array_equal(reference[field].to_numpy(dtype=values.dtype), values)
        np.testing.assert_array_equal(reference[field].to_numpy() > .5, values > .5)


def main(output):
    filterwarnings("ignore", category=ConvergenceWarning, message="Stochastic Optimizer.*")
    bars = pd.read_csv(ROOT / "hourly_ohlcv.csv.gz", parse_dates=["bar_start"])
    bars["session"] = bars["bar_start"].dt.normalize()
    bars["slot"] = (bars["bar_start"].dt.hour * 60 + bars["bar_start"].dt.minute - 555) // 60
    features, outcomes, samples = hourly_examples(bars)
    features = features.reshape(len(features), -1)
    reference = pd.read_csv(ROOT / "walk_forward_predictions.csv.gz", parse_dates=["next_bar_start"],
                            float_precision="round_trip")
    saved = dict(tuple(reference.groupby(["fold", "model"])))
    details, forecasts = [], []
    with threadpool_limits(limits=2):
        for start, fit, cal, test in walk_forward_splits(
            samples["next_bar_start"] + pd.Timedelta(hours=1), samples["next_bar_start"]
        ):
            fold = str(start.date())
            batch = samples.loc[test].assign(actual_up=outcomes[test])
            for name, model in models().items():
                indices = np.flatnonzero(fit)
                if name == "KNN" and len(indices) > 30_000:
                    indices = np.random.default_rng(SEED).choice(indices, size=30_000, replace=False)
                model.fit(features[indices], outcomes[indices])
                cal_raw = model.predict_proba(features[cal])[:, 1]
                cal_y = outcomes[cal]
                sigmoid = LogisticRegression().fit(calibration_input(cal_raw), cal_y)
                raw = model.predict_proba(features[test])[:, 1]
                current = sigmoid.predict_proba(calibration_input(raw))[:, 1]
                verify_saved(saved.pop((fold, name)), batch, raw, current)
                constrained, slope, intercept = constrained_sigmoid(sigmoid, cal_y, raw)
                variants = (
                    (CURRENT, current, float(sigmoid.coef_[0, 0]), float(sigmoid.intercept_[0])),
                    (RAW, raw, None, None),
                    (CONSTRAINED, constrained, slope, intercept),
                )
                for variant, values, coefficient, bias in variants:
                    metrics = evaluate(batch, values, coefficient, bias)
                    details.append({"fold": fold, "model": name, "variant": variant,
                                    "test_first": str(batch["session"].min().date()),
                                    "test_last": str(batch["session"].max().date()),
                                    "calibration_examples": len(cal_y), "calibration_up_share": cal_y.mean(),
                                    **metrics})
                    forecasts.append(batch.assign(fold=fold, model=name, variant=variant, probability=values))
            print(f"Verified and evaluated {fold} ({len(batch):,} test examples per model)", flush=True)
    if saved or len(details) != 14 * 3 * 3:
        raise ValueError("Comparison must cover exactly the 14 saved folds, 3 models, and 3 variants")
    pooled = []
    for (model, variant), rows in pd.concat(forecasts, ignore_index=True).groupby(["model", "variant"]):
        pooled.append({"model": model, "variant": variant,
                       **evaluate(rows, rows["probability"].to_numpy(), None, None)})
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(details).to_csv(output / "fold_results.csv", index=False, na_rep="Not calculated")
    pd.DataFrame(pooled).to_csv(output / "pooled_results.csv", index=False, na_rep="Not calculated")
    print(f"Saved {len(details)} fold results and {len(pooled)} pooled results to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
