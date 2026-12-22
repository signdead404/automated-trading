# NIFTY 50 Research

> This public archive contains source code, tests and the ticker list. The release instructions below assume you have separately supplied the local hourly data, generated results and model artifacts. A fresh clone alone cannot display the full dashboard.

A Windows desktop research app for checking whether an NSE stock's next full hourly candle closes above the current candle. The current verdict is **No proven edge**. The app also displays a separate next-session experimental score and historical price-error benchmarks.

## Open the app and run the tests

Extract the release into a folder. Use 64-bit Python 3.12 on Windows. In PowerShell, from the extracted folder, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
.\.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -v
.\.venv\Scripts\python.exe dashboard.py --check
```

Double-click `Open Dashboard.cmd` to open the PySide6 app. The older `Open Overview Preview.cmd` shortcut opens the same app. Overview, Next session, Charts, Direction models, Price forecasts, Diagnostics, Walk-forward and Data coverage all use the main window. Diagnostics includes weekly performance, probability quality, training curves, stock-level confusion counts and Prediction replay. The released files include the processed hourly archive and saved results, so startup and the tests require no download of raw market data or API credentials. Refreshing Next session requires network access. The exact versions above match the tested Python environment.

In **Charts**, search for a ticker or select one from the watchlist. Choose hourly or session bars, candles or line, an SMA or EMA overlay, and a preset or custom date range. Scroll to zoom, drag to pan, or use **Reset zoom** and **Export PNG**. The quote header shows the last displayed bar and identifies its open-to-close move. The crosshair shows the hovered candle separately. The watchlist reads existing favourites from the same local settings directory, and new chart settings are saved there. Personal settings are stored outside the release.

## Data sources and coverage

| Data | Source and limits |
|---|---|
| Hourly research archive | 384,411 bars across the fixed 50-stock list from January 1, 2021 through April 8, 2026. April 7 is the latest complete archive date, with all six expected bars for every ticker. April 8 is partial, with six bars for 35 tickers. |
| Primary intraday files | [Kaggle 15-minute NSE stock data](https://www.kaggle.com/datasets/debashis74017/stock-market-data-nifty-100-stocks-15-min-data), with gaps filled from [Kaggle minute data](https://www.kaggle.com/datasets/debashis74017/stock-market-data-nifty-50-stocks-1-min-data). BSE Ltd. on NSE uses its minute file from the [Kaggle Nifty 500 archive](https://www.kaggle.com/datasets/debashis74017/algo-trading-data-nifty-100-data-with-indicators). |
| Next session | [NSE daily market reports](https://www.nseindia.com/all-reports) and the [Economic Times RSS feed](https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2146842.cms). The ranking is price-only and the live headlines provide context. The historical comparison uses a separate [archived headlines dataset](https://www.kaggle.com/datasets/abhiaero/economic-times-headlines-india-2022-to-2025). |

The archive uses six full hourly intervals starting at 09:15 through 14:15 IST. The final 15 minutes of trading are outside those intervals. The November 2026 constituent list is applied backwards, which introduces survivorship bias. Detected vendor scale changes and audited corporate actions are documented in the [corporate-action audit](CORPORATE_ACTION_AUDIT.md). The full adjustment history remains unverified.

The release includes the saved public-market Next session snapshot. The app hides scores when it considers the close stale. The archived-news source and daily-download cache are omitted. A fresh refresh can rebuild the price-only snapshot, but its historical news comparison requires the optional `outlook_news.zip` in the app folder.

## Evaluation method

Each prediction uses three completed consecutive hourly bars from the same stock and session. The five inputs per bar cover the candle body, range, close position, relative volume and time of day. Relative volume uses only earlier observations from the same ticker, source segment and hourly slot. The label is whether the next full bar closes above the last input bar's close. Flat is grouped with down. Research windows respect source boundaries and exclude the audited structural-event sessions.

The 14-fold walk-forward study uses expanding training windows, a separate preceding month for sigmoid calibration, and the following quarter for evaluation. Scaling and the training-prior probability baseline are fit on training rows. The decision is up only above 0.5. Balanced accuracy is compared with always up. Brier score compares probabilities with outcomes. Gain intervals use 2,000 paired moving-block bootstrap draws, with five-session blocks that keep every stock in a session together.

The backtest allocates equal weights across eligible stocks, trades positive signals from the next hourly open to its close, and leaves other allocations in cash. It subtracts 5, 10 or 20 bp per round trip and compounds across timestamps. The results depend on assumed opening fills and simplified costs. They do not establish that live execution would achieve those returns.

## Recorded findings

| Walk-forward model | Balanced accuracy | Gain vs always up, 95% CI (pp) | Net at 5 bp | Net at 10 bp | Net at 20 bp |
|---|---:|---|---:|---:|---:|
| ANN 64–32 | 49.86% | −0.14 [−0.67, +0.45] | −27.69% | −48.62% | −74.08% |
| KNN | 49.52% | −0.48 [−0.96, +0.05] | −29.24% | −49.69% | −74.58% |
| Logistic regression | 49.87% | −0.13 [−0.67, +0.52] | −30.12% | −51.64% | −76.85% |

- **Retrospective direction results.** The earlier 2026 benchmark had 51.49% balanced accuracy for the PyTorch ANN and 50.91% for KNN. It is one already reviewed period. The walk-forward ANN is a separate scikit-learn implementation.
- **Calibration.** The current sigmoid produced single-class decisions in 14 of 42 model–fold pairs. On the same reviewed data, raw logistic regression gained 0.50 pp versus always up with a nominal 95% interval of [+0.07, +0.92], but lost 32.86% after 10 bp costs. All nine pooled model–variant combinations lost money even at 5 bp. The comparison was exploratory and left the current sigmoid as the dashboard default. See the included `calibration-exploration` results in the release.
- **Price forecasts.** Walk-forward Ridge MAE was 31.62 bp versus 31.56 bp for flat price. In the earlier reviewed 2026 benchmark, XGBoost scored 36.73 bp versus 36.69 bp for flat price.
- **Next session.** Over 11,588 historical daily examples, price only scored 49.31% and price plus archived headlines 49.32% balanced accuracy. Both were below the 50% baseline.

## Known issues and release scope

- All hourly test folds through April 8, 2026 have already been reviewed. Source consistency, volume differences, corporate actions, the fixed ticker list, and assumed fills limit the findings.
- The proposed April 9–September 30, 2026 one-time test was **not run**. Test performance remains **unused** and no test performance was computed. The pre-test decision disagreement was **1.064%** against the proposed **1.00%** limit. The 120-session window had low power for the previously seen gain. See [project notes](PROJECT_NOTES.md).
- The Next session freshness check uses expected weekdays and can conservatively hide scores around exchange holidays. The desktop dashboard requires PySide6 and shares one window across all screens.
- The clean release omits credentials, user settings, caches, private files and the large raw vendor archives. Rebuilding the historical research from scratch requires the separately sourced files `kaggle.zip`, `kaggle_minute.zip`, and `BSE_minute.csv` in the app folder. The historical rebuild entry points are `experiment.py`, `price_forecast.py`, and `walk_forward.py`. They are unnecessary for opening the saved release. Source data may be subject to provider terms.

