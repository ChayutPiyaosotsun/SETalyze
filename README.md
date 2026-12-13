# 📈 SETalyze

Forecasts the next 7 daily closing prices for stocks in Thailand's SET50 index, using technical indicators, fundamentals and news features.

## How it works

1. **Price and fundamental data**: one CSV per stock (OHLC, volume, P/E, P/BV, EPS, F-Score, EMA 25/50/200, MACD, RSI).
2. **News features**: per-date topic columns; values from non-trading days are added to the previous trading day.
3. **Model**: [Darts](https://github.com/unit8co/darts) `TransformerModel` (3-step input, 7-step output, 15 epochs) with the features above as past covariates.
4. **Output**: rolling forecasts over the last 60 trading days plus the days ahead, written to `result/Prediction.csv`.

## Run

```bash
pip install darts torch pandas numpy scikit-learn
python src/prediction.py   # run from the repository root
```

Written in 2023: newer Darts or pandas releases may need code changes. The date formatting (`%-d`) works on Linux and macOS, not Windows.

## Project layout

```
data/     stock and news datasets
src/      prediction.py
result/   Prediction.csv
```

## Limitations

No backtest metrics are reported yet. This is a learning project, not investment advice.
