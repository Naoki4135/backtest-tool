"""OHLCV data fetching from Bybit via ccxt with local CSV caching."""

import os
import sys

import ccxt
import pandas as pd


def fetch_ohlcv(
    symbol: str,
    timeframe: str,
    start_date: str,
    end_date: str,
    cache_dir: str = "data",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV data from Bybit with pagination and CSV caching.

    Args:
        symbol: Trading pair (e.g. "BTC/USDT").
        timeframe: Candle interval (e.g. "5m", "1h").
        start_date: Start date as "YYYY-MM-DD".
        end_date: End date as "YYYY-MM-DD".
        cache_dir: Directory for cached CSV files.
        use_cache: If True, load from cache when available.

    Returns:
        DataFrame with columns [open, high, low, close, volume] and
        a UTC DatetimeIndex named 'timestamp'.
    """
    safe_symbol = symbol.replace("/", "_")
    cache_file = os.path.join(
        cache_dir, f"{safe_symbol}_{timeframe}_{start_date}_{end_date}.csv"
    )

    if use_cache and os.path.exists(cache_file):
        df = pd.read_csv(cache_file, parse_dates=["timestamp"], index_col="timestamp")
        print(f"Loaded {len(df)} candles from cache: {cache_file}")
        return df

    exchange = ccxt.bybit({"enableRateLimit": True})

    since_ms = exchange.parse8601(f"{start_date}T00:00:00Z")
    end_ms = exchange.parse8601(f"{end_date}T23:59:59Z")
    limit = 200

    all_candles: list[list] = []
    fetched = 0

    print(f"Fetching {symbol} {timeframe} data from Bybit ({start_date} to {end_date})...")

    while since_ms < end_ms:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=limit)
        if not candles:
            break
        all_candles.extend(candles)
        fetched += len(candles)
        since_ms = candles[-1][0] + 1

        sys.stdout.write(f"\r  Fetched {fetched} candles...")
        sys.stdout.flush()

        if len(candles) < limit:
            break

    print(f"\r  Fetched {fetched} candles total.     ")

    if not all_candles:
        raise ValueError(f"No data returned for {symbol} {timeframe} in the specified date range.")

    df = pd.DataFrame(
        all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp")
    df = df[~df.index.duplicated(keep="first")]
    df = df[df.index <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)]

    os.makedirs(cache_dir, exist_ok=True)
    df.to_csv(cache_file)
    print(f"  Cached to: {cache_file}")

    return df
