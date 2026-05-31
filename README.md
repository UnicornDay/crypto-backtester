# Crypto Backtester

A small Python script for backtesting a daily simple moving average crossover
strategy on Yahoo Finance crypto data via `yfinance`.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe backtest_sma.py
```

Offline smoke test:

```powershell
.\.venv\Scripts\python.exe backtest_sma.py --sample-data
```

Optional parameters:

```powershell
.\.venv\Scripts\python.exe backtest_sma.py --ticker ETH-USD --fast-window 10 --slow-window 40
```
