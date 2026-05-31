"""Backtest a simple moving average crossover strategy on crypto data.

The script downloads daily BTC-USD prices from Yahoo Finance with yfinance,
computes a long-only 20/50 SMA crossover signal, and prints summary metrics.
"""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yfinance as yf


TRADING_DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class BacktestConfig:
    ticker: str = "BTC-USD"
    start: str = "2020-01-01"
    fast_window: int = 20
    slow_window: int = 50
    sample_data: bool = False


def parse_args() -> BacktestConfig:
    parser = argparse.ArgumentParser(
        description="Backtest a daily SMA crossover strategy with yfinance data."
    )
    parser.add_argument("--ticker", default=BacktestConfig.ticker)
    parser.add_argument("--start", default=BacktestConfig.start)
    parser.add_argument("--fast-window", type=int, default=BacktestConfig.fast_window)
    parser.add_argument("--slow-window", type=int, default=BacktestConfig.slow_window)
    parser.add_argument(
        "--sample-data",
        action="store_true",
        help="Run the backtest on deterministic local sample data instead of Yahoo Finance.",
    )
    args = parser.parse_args()

    if args.fast_window <= 0 or args.slow_window <= 0:
        raise ValueError("Moving-average windows must be positive integers.")
    if args.fast_window >= args.slow_window:
        raise ValueError("fast_window must be smaller than slow_window.")

    return BacktestConfig(
        ticker=args.ticker,
        start=args.start,
        fast_window=args.fast_window,
        slow_window=args.slow_window,
        sample_data=args.sample_data,
    )


def make_sample_prices() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=365, freq="D")
    trend = pd.Series(range(len(dates)), index=dates, dtype=float) * 0.85
    cycle = pd.Series(
        [((day % 30) - 15) * 1.2 for day in range(len(dates))],
        index=dates,
        dtype=float,
    )
    prices = 7_500 + trend + cycle
    return pd.DataFrame({"close": prices}, index=dates)


def download_prices(config: BacktestConfig) -> pd.DataFrame:
    if config.sample_data:
        return make_sample_prices()

    cache_dir = Path(tempfile.gettempdir()) / "crypto-backtester" / "yfinance"
    cache_dir.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache_dir))

    data = yf.download(
        config.ticker,
        start=config.start,
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if data.empty:
        raise RuntimeError(f"No price data returned for {config.ticker}.")

    prices = data.loc[:, ["Close"]].rename(columns={"Close": "close"}).dropna()
    if len(prices) <= config.slow_window:
        raise RuntimeError(
            f"Not enough observations for a {config.slow_window}-day slow SMA."
        )

    return prices


def run_backtest(prices: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    result = prices.copy()
    result["fast_sma"] = result["close"].rolling(config.fast_window).mean()
    result["slow_sma"] = result["close"].rolling(config.slow_window).mean()
    result["signal"] = (result["fast_sma"] > result["slow_sma"]).astype(int)
    result["position"] = result["signal"].shift(1).fillna(0)
    result["asset_return"] = result["close"].pct_change().fillna(0)
    result["strategy_return"] = result["position"] * result["asset_return"]
    result["buy_hold_equity"] = (1 + result["asset_return"]).cumprod()
    result["strategy_equity"] = (1 + result["strategy_return"]).cumprod()
    return result.dropna()


def max_drawdown(equity_curve: pd.Series) -> float:
    rolling_peak = equity_curve.cummax()
    drawdown = equity_curve / rolling_peak - 1
    return float(drawdown.min())


def annualized_sharpe(returns: pd.Series) -> float:
    volatility = returns.std()
    if volatility == 0 or pd.isna(volatility):
        return 0.0
    return float((returns.mean() / volatility) * (TRADING_DAYS_PER_YEAR**0.5))


def summarize(backtest: pd.DataFrame, config: BacktestConfig) -> dict[str, float | str]:
    strategy_total_return = backtest["strategy_equity"].iloc[-1] - 1
    buy_hold_total_return = backtest["buy_hold_equity"].iloc[-1] - 1

    return {
        "ticker": config.ticker,
        "start": str(backtest.index.min().date()),
        "end": str(backtest.index.max().date()),
        "fast_window": config.fast_window,
        "slow_window": config.slow_window,
        "strategy_total_return": strategy_total_return,
        "buy_hold_total_return": buy_hold_total_return,
        "strategy_max_drawdown": max_drawdown(backtest["strategy_equity"]),
        "strategy_sharpe": annualized_sharpe(backtest["strategy_return"]),
    }


def main() -> None:
    config = parse_args()
    prices = download_prices(config)
    backtest = run_backtest(prices, config)
    stats = summarize(backtest, config)

    print("SMA Crossover Backtest")
    print("======================")
    print(f"Ticker: {stats['ticker']}")
    print(f"Period: {stats['start']} to {stats['end']}")
    print(f"Windows: {stats['fast_window']} / {stats['slow_window']}")
    print(f"Strategy return: {stats['strategy_total_return']:.2%}")
    print(f"Buy & hold return: {stats['buy_hold_total_return']:.2%}")
    print(f"Strategy max drawdown: {stats['strategy_max_drawdown']:.2%}")
    print(f"Strategy Sharpe: {stats['strategy_sharpe']:.2f}")


if __name__ == "__main__":
    main()
