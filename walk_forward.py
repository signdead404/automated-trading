"""Rebuild retrospective walk-forward metrics without rewriting the archive."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment import ROOT, SEED, hourly_examples
from research_checks import binary_gain, hourly_backtest, walk_forward_splits


def calibration_input(p):
    probabilities = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(probabilities / (1 - probabilities)).reshape(-1, 1)


def models():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=31, n_jobs=2)),
        "ANN 64–32 (walk-forward)": make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=1024,
                                           max_iter=12, random_state=SEED)
        ),
    }


def main():
    from threadpoolctl import threadpool_limits
    from warnings import filterwarnings
    from sklearn.exceptions import ConvergenceWarning

    filterwarnings("ignore", category=ConvergenceWarning, message="Stochastic Optimizer.*")
    bars = pd.read_csv(ROOT / "hourly_ohlcv.csv.gz", parse_dates=["bar_start"])
    bars["session"] = bars["bar_start"].dt.normalize()
    bars["slot"] = (bars["bar_start"].dt.hour * 60 + bars["bar_start"].dt.minute - 555) // 60
    features, outcomes, samples = hourly_examples(bars)
    features = features.reshape(len(features), -1)
    rows, diagnostics = [], []
    target_bps = (samples["next_close"] / samples["close"] - 1) * 10_000
    with threadpool_limits(limits=2):
        for start, fit, cal, test in walk_forward_splits(
            samples["next_bar_start"] + pd.Timedelta(hours=1), samples["next_bar_start"]
        ):
            batch = samples.loc[test].assign(
                actual_up=outcomes[test],
                base_probability=float(outcomes[fit].mean()),
                fold=str(start.date()),
            )
            if np.unique(outcomes[cal]).size < 2:
                continue
            for name, model in models().items():
                indices = np.flatnonzero(fit)
                if name == "KNN" and len(indices) > 30_000:
                    indices = np.random.default_rng(SEED).choice(indices, size=30_000, replace=False)
                model.fit(features[indices], outcomes[indices])
                calibrator = LogisticRegression().fit(
                    calibration_input(model.predict_proba(features[cal])[:, 1]), outcomes[cal]
                )
                raw = model.predict_proba(features[test])[:, 1]
                calibrated = calibrator.predict_proba(calibration_input(raw))[:, 1]
                rows.append(batch.assign(model=name, raw=raw, probability_up=calibrated))
            ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
            ridge.fit(features[fit], target_bps[fit])
            diagnostics.append(batch.assign(predicted_bps=ridge.predict(features[test]), actual_bps=target_bps[test]))
            print(f"{start.date()}: fit {fit.sum():,}, calibrate {cal.sum():,}, evaluate {test.sum():,}", flush=True)

    predictions = pd.concat(rows, ignore_index=True)
    price_rows = pd.concat(diagnostics, ignore_index=True)
    summary = {
        "first": str(predictions["session"].min().date()),
        "last": str(predictions["session"].max().date()),
        "folds": predictions["fold"].nunique(),
        "retrospective": True,
        "direction": [],
        "backtest": [],
        "price": {
            "examples": len(price_rows),
            "ridge_mae_bps": float((price_rows["predicted_bps"] - price_rows["actual_bps"]).abs().mean()),
            "flat_mae_bps": float(price_rows["actual_bps"].abs().mean()),
        },
    }
    for name, batch in predictions.groupby("model"):
        y = batch["actual_up"]
        estimates = batch["probability_up"] > 0.5
        baseline = np.ones(len(batch), dtype=int)
        interval = binary_gain(y, estimates, baseline, batch["next_bar_start"])
        summary["direction"].append({
            "model": name, "examples": len(batch), "balanced_accuracy": balanced_accuracy_score(y, estimates),
            "roc_auc": roc_auc_score(y, batch["probability_up"]),
            "raw_brier": brier_score_loss(y, batch["raw"]),
            "calibrated_brier": brier_score_loss(y, batch["probability_up"]),
            "baseline_brier": brier_score_loss(y, batch["base_probability"]),
            "gain_interval": interval,
        })
        for cost in (5, 10, 20):
            summary["backtest"].append({"model": name, **hourly_backtest(
                batch["next_bar_start"], batch["next_open"], batch["next_close"], estimates, cost
            )})
    baseline_batch = predictions.loc[predictions["model"].eq("Logistic regression")]
    for cost in (5, 10, 20):
        summary["backtest"].append({"model": "Always long", **hourly_backtest(
            baseline_batch["next_bar_start"], baseline_batch["next_open"], baseline_batch["next_close"],
            np.ones(len(baseline_batch), dtype=bool), cost
        )})
    summary["backtest"].append({"model": "Cash", **hourly_backtest(
        baseline_batch["next_bar_start"], baseline_batch["next_open"], baseline_batch["next_close"],
        np.zeros(len(baseline_batch), dtype=bool), 0
    )})
    predictions.to_csv(ROOT / "walk_forward_predictions.csv.gz", index=False)
    target = ROOT / "walk_forward_summary.json"
    target.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(target, flush=True)


if __name__ == "__main__":
    main()
