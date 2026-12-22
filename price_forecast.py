"""Benchmark next-hour return forecasts on the saved hourly candles."""

import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from experiment import ROOT, SEED, make_examples


BASELINE = "Flat-price baseline"


def evaluate(rows, returns, model, period):
    forecasts = rows.assign(model=model, predicted_return=returns)
    forecasts["predicted_close"] = forecasts["close"] * (1 + returns)
    error = forecasts["predicted_close"] - forecasts["next_close"]
    error_bps = error / forecasts["close"] * 10_000
    metrics = {
        "model": model,
        "period": period,
        "examples": len(rows),
        "return_mae_bps": error_bps.abs().mean(),
        "return_rmse_bps": np.sqrt(error_bps.pow(2).mean()),
        "price_mae_inr": error.abs().mean(),
    }
    return metrics, forecasts


def main():
    bars = pd.read_csv(ROOT / "hourly_ohlcv.csv.gz", parse_dates=["bar_start"])
    bars = bars.sort_values(["ticker", "bar_start"]).reset_index(drop=True)
    bars["session"] = bars["bar_start"].dt.normalize()
    bars["slot"] = (bars["bar_start"].dt.hour * 60 + bars["bar_start"].dt.minute - 555) // 60
    examples, spans, metadata = make_examples(bars)
    train, validation, test = [features.reshape(len(features), -1) for features, _ in examples]
    train_rows, validation_rows, test_rows = metadata
    target = (train_rows["next_close"] / train_rows["close"] - 1) * 10_000
    models = {
        BASELINE: DummyRegressor(strategy="constant", constant=0),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Random forest": RandomForestRegressor(n_estimators=60, max_depth=7, min_samples_leaf=60,
                                                n_jobs=3, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.04,
                                 objective="reg:absoluteerror", n_jobs=3, random_state=SEED),
    }
    validation_metrics = []
    for name, model in models.items():
        model.fit(train, target)
        metrics, _ = evaluate(validation_rows, model.predict(validation) / 10_000, name, "validation")
        validation_metrics.append(metrics)
        print(f"{name} validation MAE: {metrics['return_mae_bps']:.3f} bp", flush=True)
    ranked = sorted(validation_metrics, key=lambda row: row["return_mae_bps"])
    winner = ranked[0]["model"]
    best_regressor = next(row["model"] for row in ranked if row["model"] != BASELINE)

    test_metrics, predictions = [], []
    for name in dict.fromkeys([best_regressor, BASELINE]):
        metrics, forecasts = evaluate(test_rows, models[name].predict(test) / 10_000, name, "2026 benchmark")
        test_metrics.append(metrics)
        predictions.append(forecasts)
    pd.DataFrame(ranked + test_metrics).to_csv(ROOT / "price_forecast_results.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(ROOT / "price_forecast_predictions.csv", index=False)
    (ROOT / "price_forecast_summary.json").write_text(json.dumps({
        "selected_model": winner,
        "best_regressor": best_regressor,
        "periods": dict(zip(["train", "validation", "benchmark"], spans)),
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(test_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
