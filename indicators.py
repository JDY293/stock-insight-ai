import numpy as np
import pandas as pd

INDICATOR_COLUMNS = [
    "sma_5", "sma_20", "sma_60",
    "ema_12", "ema_26",
    "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "bb_mid", "bb_upper", "bb_lower",
    "vol_ma_20", "vol_change_pct",
    "ret_5d_pct", "ret_20d_pct",
    "rel_ret_5d_pct",
    "h_price_chg", "h_vol_chg",
]


def compute_indicators(
    daily_df: pd.DataFrame,
    market_df: pd.DataFrame | None = None,
    hourly_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Calculates 17 technical indicators requested for STOCK INSIGHT AI.
    Missing values are preserved as NaN (never silently replaced with 0).
    """
    required = {"trade_date", "open", "high", "low", "close", "volume"}
    missing = required - set(daily_df.columns)
    if missing:
        raise ValueError(f"daily_df missing required columns: {sorted(missing)}")

    df = daily_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df = df.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    # Moving averages
    df["sma_5"] = close.rolling(5, min_periods=5).mean()
    df["sma_20"] = close.rolling(20, min_periods=20).mean()
    df["sma_60"] = close.rolling(60, min_periods=60).mean()
    df["ema_12"] = close.ewm(span=12, adjust=False).mean()
    df["ema_26"] = close.ewm(span=26, adjust=False).mean()

    # RSI 14 (Wilder smoothing)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = np.where((loss == 0) & (gain > 0), 100.0, 100.0 - (100.0 / (1.0 + rs)))
    df.loc[close.index[:14], "rsi_14"] = np.nan

    # MACD
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Bollinger Bands (20, 2)
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    df["bb_mid"] = df["sma_20"]
    df["bb_upper"] = df["sma_20"] + 2.0 * bb_std
    df["bb_lower"] = df["sma_20"] - 2.0 * bb_std

    # Volume & returns
    df["vol_ma_20"] = vol.rolling(20, min_periods=20).mean()
    df["vol_change_pct"] = vol.replace(0, np.nan).pct_change() * 100.0
    df["ret_5d_pct"] = close.pct_change(5) * 100.0
    df["ret_20d_pct"] = close.pct_change(20) * 100.0

    # Relative return vs market index
    if market_df is not None and not market_df.empty:
        mkt = market_df.copy()
        mkt["trade_date"] = pd.to_datetime(mkt["trade_date"]).dt.date
        mkt = mkt.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")
        mkt["mkt_ret_5d"] = mkt["close"].astype(float).pct_change(5) * 100.0
        df = df.merge(mkt[["trade_date", "mkt_ret_5d"]], on="trade_date", how="left")
        df["rel_ret_5d_pct"] = df["ret_5d_pct"] - df["mkt_ret_5d"]
        df.drop(columns=["mkt_ret_5d"], inplace=True)
    else:
        df["rel_ret_5d_pct"] = np.nan

    # Hourly price & volume change
    if hourly_df is not None and not hourly_df.empty:
        h = hourly_df.copy()
        h["bar_start_at"] = pd.to_datetime(h["bar_start_at"])
        h = h.sort_values("bar_start_at").drop_duplicates(subset=["bar_start_at"], keep="last")
        h["h_price_chg"] = h["close"].astype(float).pct_change() * 100.0
        h["h_vol_chg"] = h["volume"].astype(float).replace(0, np.nan).pct_change() * 100.0
        h["trade_date"] = h["bar_start_at"].dt.date
        latest_h = h.groupby("trade_date", as_index=False).last()[["trade_date", "h_price_chg", "h_vol_chg"]]
        df = df.merge(latest_h, on="trade_date", how="left")
    else:
        df["h_price_chg"] = np.nan
        df["h_vol_chg"] = np.nan

    return df


def row_to_clean_dict(row: pd.Series) -> dict:
    out = {}
    for col in INDICATOR_COLUMNS:
        val = row.get(col, np.nan)
        out[col] = None if pd.isna(val) else round(float(val), 6)
    return out
