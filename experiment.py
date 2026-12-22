"""Build and benchmark same-session NSE hourly direction forecasts."""

from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from xgboost import XGBClassifier

from research_checks import event_mask, source_segments

ROOT = Path(__file__).resolve().parent
SEED = 42
BAR_COLUMNS = ["open", "high", "low", "close", "volume"]


def load_bars():
    universe = set(pd.read_csv(ROOT / "constituents.csv")["Symbol"].str.strip())
    if len(universe) != 50:
        raise ValueError(f"Expected 50 constituent symbols, got {len(universe)}")
    hourly = []
    missing = []
    with ExitStack() as stack:
        sources = []
        # Prefer 15-minute history where it is complete, then fill gaps from minute archives.
        for filename, interval, suffix in [("kaggle.zip", 15, "_15minute.csv"),
                                           ("kaggle_minute.zip", 1, "_minute.csv")]:
            path = ROOT / filename
            if path.exists():
                archive = stack.enter_context(ZipFile(path))
                files = {Path(name).name.removesuffix(suffix): name
                         for name in archive.namelist() if name.endswith(suffix)}
                updated_mm = next((name for name in archive.namelist()
                                   if Path(name).name == "MM_minute_new.csv"), None)
                if updated_mm:
                    files["M&M"] = updated_mm
                sources.append((archive, files, interval, filename))
        for symbol in sorted(universe):
            candidates = []
            for archive, files, interval, filename in sources:
                key = symbol if symbol in files else ({"M&M": "MM"}.get(symbol))
                if key not in files:
                    continue
                with archive.open(files[key]) as source:
                    data = pd.read_csv(source, usecols=["date", *BAR_COLUMNS], parse_dates=["date"])
                bars = aggregate(data, interval)
                if not bars.empty:
                    candidates.append(bars.assign(source=filename))
            if symbol == "BSE" and (ROOT / "BSE_minute.csv").exists():
                data = pd.read_csv(ROOT / "BSE_minute.csv", usecols=["date", *BAR_COLUMNS],
                                   parse_dates=["date"])
                bars = aggregate(data, 1)
                if not bars.empty:
                    candidates.append(bars.assign(source="BSE_minute.csv"))
            if not candidates:
                missing.append(symbol)
                continue
            combined = pd.concat(candidates).drop_duplicates(["session", "slot"])
            hourly.append(combined.sort_values(["session", "slot"]).assign(
                ticker=symbol,
                bar_start=lambda x: x["session"] + pd.to_timedelta(555 + 60 * x["slot"], unit="min"),
            ))
    bars = pd.concat(hourly, ignore_index=True)
    assert not bars.duplicated(["ticker", "bar_start"]).any()
    bars[["ticker", "bar_start", *BAR_COLUMNS, "source"]].to_csv(ROOT / "hourly_ohlcv.csv.gz", index=False)
    coverage = bars.groupby("ticker")["bar_start"].agg(first="min", last="max", bars="size")
    coverage.to_csv(ROOT / "coverage.csv")
    print(f"{len(bars):,} bars, {len(coverage)} tickers; unavailable: {', '.join(missing)}", flush=True)
    return bars, missing


def aggregate(data, interval):
    data = data.loc[data["date"].between("2021-01-01", "2026-12-31 23:59:59")]
    data = data.drop_duplicates().sort_values("date")
    minutes = data["date"].dt.hour * 60 + data["date"].dt.minute - 555
    valid = (minutes.between(0, 359) & minutes.mod(interval).eq(0)
             & data["date"].dt.second.eq(0) & ~data["date"].duplicated(keep=False)
             & data[BAR_COLUMNS].notna().all(axis=1)
             & data[["open", "close"]].min(axis=1).ge(data["low"])
             & data[["open", "close"]].max(axis=1).le(data["high"])
             & data["low"].gt(0) & data["volume"].ge(0))
    data = data.loc[valid].assign(
        session=lambda x: x["date"].dt.normalize(),
        slot=minutes.loc[valid] // 60,
    )
    bars = data.groupby(["session", "slot"], as_index=False).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), parts=("date", "size"),
    )
    return bars.loc[bars["parts"].eq(60 // interval)].drop(columns="parts")


def chart(bars):
    tickers = [symbol for symbol in ("RELIANCE", "TCS", "INFY", "HDFCBANK")
               if symbol in set(bars["ticker"])]
    fig, axes = plt.subplots(len(tickers), 1, figsize=(10, 2.4 * len(tickers)), squeeze=False)
    for ticker, axis in zip(tickers, axes[:, 0]):
        recent = bars.loc[bars["ticker"].eq(ticker)].tail(60)
        for position, row in enumerate(recent.itertuples()):
            color = "#087e68" if row.close >= row.open else "#be4941"
            axis.vlines(position, row.low, row.high, color=color, linewidth=0.8)
            axis.add_patch(Rectangle((position - 0.32, min(row.open, row.close)), 0.64,
                                     max(abs(row.open - row.close), 0.01), color=color))
        axis.autoscale_view()
        positions = np.arange(0, len(recent), 12)
        axis.set_xticks(positions, recent["bar_start"].iloc[positions].dt.strftime("%d %b %H:%M"))
        axis.set_ylabel("Price (₹)")
        axis.set_title(ticker, loc="left", fontweight="bold")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("NSE hourly candles · latest 60 available bars per stock", fontweight="bold")
    fig.supxlabel("Bar start (IST); gaps between sessions compressed")
    fig.tight_layout()
    fig.savefig(ROOT / "hourly_chart.png", dpi=160)
    plt.close(fig)


def hourly_examples(bars):
    bars = bars.sort_values(["ticker", "bar_start"]).reset_index(drop=True)
    daily = bars.groupby(["ticker", "session"], sort=False)
    segments = source_segments(bars["ticker"], bars["session"], bars["open"], bars["close"],
                               bars.get("source"))
    past_volume = bars.groupby([bars["ticker"], segments, bars["slot"]])["volume"].transform(
        lambda volume: volume.shift(1).rolling(20, min_periods=5).median()
    )
    features = pd.DataFrame({
        "body": np.log(bars["close"] / bars["open"]),
        "range": np.log(bars["high"] / bars["low"]),
        "close_position": (bars["close"] - bars["low"]) / (bars["high"] - bars["low"]).clip(lower=0.001),
        "relative_volume": np.log1p(bars["volume"] / past_volume.clip(lower=1)),
        "time_of_day": bars["slot"] / 5,
    })
    windows = [features.groupby([bars["ticker"], bars["session"]]).shift(lag)
               for lag in (2, 1, 0)]
    next_close = daily["close"].shift(-1)
    valid = (daily["slot"].shift(2).eq(bars["slot"] - 2)
             & daily["slot"].shift(-1).eq(bars["slot"] + 1)
             & segments.eq(segments.groupby([bars["ticker"], bars["session"]]).shift(2))
             & segments.eq(segments.groupby([bars["ticker"], bars["session"]]).shift(-1))
             & ~event_mask(bars["ticker"], bars["session"])
             & pd.concat(windows, axis=1).notna().all(axis=1))
    x = np.stack([frame.loc[valid].to_numpy(dtype=np.float32) for frame in windows], axis=1)
    y = next_close.loc[valid].gt(bars.loc[valid, "close"]).to_numpy(dtype=np.int64)
    example_bars = bars.loc[valid, ["ticker", "bar_start", "close", "session"]].copy()
    example_bars["next_bar_start"] = example_bars["bar_start"] + pd.Timedelta(hours=1)
    example_bars["next_close"] = next_close.loc[example_bars.index]
    example_bars["next_open"] = daily["open"].shift(-1).loc[example_bars.index]
    return x, y, example_bars.reset_index(drop=True)


def make_examples(bars):
    x, y, example_bars = hourly_examples(bars)
    dates = example_bars["session"]
    split = [dates.lt("2025-01-01"), dates.dt.year.eq(2025), dates.dt.year.eq(2026)]
    if not all(mask.any() for mask in split):
        days = np.sort(dates.unique())
        valid_start, test_start = days[int(len(days) * 0.70)], days[int(len(days) * 0.85)]
        split = [dates.lt(valid_start), dates.ge(valid_start) & dates.lt(test_start), dates.ge(test_start)]
    spans = [{"start": str(dates[mask].min().date()), "end": str(dates[mask].max().date()),
              "examples": int(mask.sum())} for mask in split]
    return [(x[mask], y[mask]) for mask in split], spans, [example_bars.loc[mask] for mask in split]


def scores(y, probabilities):
    predictions = probabilities > 0.5
    return {"balanced_accuracy": balanced_accuracy_score(y, predictions),
            "accuracy": accuracy_score(y, predictions),
            "roc_auc": roc_auc_score(y, probabilities)}


def train_classical(train, validation):
    x, y = train
    vx, vy = validation
    x = x.reshape(len(x), -1)
    vx = vx.reshape(len(vx), -1)
    models = {
        "Always up": DummyClassifier(strategy="constant", constant=1),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Gaussian naive Bayes": GaussianNB(),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=31, n_jobs=2)),
        "Decision tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=30,
                                                random_state=SEED, n_jobs=3),
        "XGBoost": XGBClassifier(n_estimators=160, max_depth=3, learning_rate=0.05,
                                 subsample=0.85, eval_metric="logloss", n_jobs=3, random_state=SEED),
    }
    evaluated = []
    for name, model in models.items():
        # Bound the cost of exact neighbor search on a laptop.
        indices = (np.random.default_rng(SEED).choice(len(x), 30_000, replace=False)
                   if name == "KNN" and len(x) > 30_000 else np.arange(len(x)))
        model.fit(x[indices], y[indices])
        row = {"model": name, "family": "classical", "training_rows": len(indices),
               **scores(vy, model.predict_proba(vx)[:, 1])}
        evaluated.append(row)
        print(name, round(row["balanced_accuracy"], 5), flush=True)
    return models, evaluated


class SequenceClassifier(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.lstm = nn.LSTM(5, width, num_layers=layers, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1]).squeeze(-1)


def train_neural(train, validation):
    x, y = train
    vx, vy = validation
    scaler = StandardScaler().fit(x.reshape(-1, x.shape[-1]))

    def tensor(array):
        return torch.from_numpy(scaler.transform(array.reshape(-1, array.shape[-1]))
                                .reshape(array.shape).astype(np.float32))

    tx, ty, tv = tensor(x), torch.from_numpy(y.astype(np.float32)), tensor(vx)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    models = {
        "ANN 32": nn.Sequential(nn.Flatten(), nn.Linear(15, 32), nn.ReLU(), nn.Linear(32, 1), nn.Flatten(0)),
        "ANN 64-32": nn.Sequential(nn.Flatten(), nn.Linear(15, 64), nn.ReLU(), nn.Dropout(0.15),
                                   nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Flatten(0)),
        "ANN 128-64-32": nn.Sequential(nn.Flatten(), nn.Linear(15, 128), nn.ReLU(), nn.Dropout(0.25),
                                       nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                                       nn.Linear(32, 1), nn.Flatten(0)),
        "LSTM 24": SequenceClassifier(24, 1),
        "LSTM 32x2": SequenceClassifier(32, 2),
    }
    trials = []
    for name, model in models.items():
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss_function = nn.BCEWithLogitsLoss()
        best_score, best_state, best_epoch = -1, None, 0
        for epoch in range(1, 13):
            model.train()
            for batch in torch.randperm(len(tx)).split(1024):
                optimizer.zero_grad()
                loss = loss_function(model(tx[batch]), ty[batch])
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                probabilities = torch.cat([model(part).sigmoid() for part in tv.split(2048)]).numpy()
            metrics = scores(vy, probabilities)
            trials.append({"model": name, "family": "neural", "epoch": epoch,
                           "training_rows": len(tx), **metrics})
            if metrics["balanced_accuracy"] > best_score:
                best_score = metrics["balanced_accuracy"]
                best_epoch = epoch
                best_state = {key: value.clone() for key, value in model.state_dict().items()}
            if epoch - best_epoch >= 3:
                break
        model.load_state_dict(best_state)
        print(name, round(best_score, 5), "epoch", best_epoch, flush=True)
    return models, trials, tensor


def main():
    bars, missing = load_bars()
    chart(bars)
    (train, validation, test), spans, example_bars = make_examples(bars)
    test_bars = example_bars[-1]
    print(spans, flush=True)
    classical, classical_rows = train_classical(train, validation)
    neural, neural_rows, tensor = train_neural(train, validation)
    trials = pd.DataFrame(classical_rows + neural_rows)
    trials.to_csv(ROOT / "validation_trials.csv", index=False)
    leaderboard = (trials.sort_values("balanced_accuracy", ascending=False, kind="stable")
                   .drop_duplicates("model"))
    leaderboard.to_csv(ROOT / "validation_leaderboard.csv", index=False)
    best_classical = leaderboard.query("family == 'classical' and model != 'Always up'").iloc[0]["model"]
    best_neural = leaderboard.query("family == 'neural'").iloc[0]["model"]
    x, y = test
    outputs = []
    prediction_rows = []
    for name in [best_classical, best_neural, "Always up"]:
        if name in classical:
            probabilities = classical[name].predict_proba(x.reshape(len(x), -1))[:, 1]
        else:
            neural[name].eval()
            with torch.inference_mode():
                probabilities = torch.cat([neural[name](part).sigmoid()
                                           for part in tensor(x).split(2048)]).numpy()
        outputs.append({"model": name, **scores(y, probabilities)})
        prediction_rows.append(test_bars.assign(
            model=name, probability_up=probabilities, predicted_up=probabilities > 0.5, actual_up=y,
        ))
    pd.DataFrame(outputs).to_csv(ROOT / "test_results.csv", index=False)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions.sort_values(["bar_start", "ticker", "model"]).to_csv(
        ROOT / "holdout_predictions.csv", index=False
    )
    summary = {"hourly_rows": len(bars), "tickers": bars["ticker"].nunique(), "missing": sorted(missing),
               "first_bar": str(bars.bar_start.min()), "last_bar": str(bars.bar_start.max()),
               "periods": dict(zip(["train", "validation", "test"], spans)),
               "validation_winner": leaderboard.iloc[0]["model"],
               "best_classical": best_classical, "best_neural": best_neural}
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(outputs).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
