from datetime import datetime, date, timedelta, timezone
from zoneinfo import ZoneInfo
import pandas as pd

try:
    import FinanceDataReader as fdr
    HAS_FDR = True
except ImportError:
    fdr = None
    HAS_FDR = False

try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    yf = None
    HAS_YF = False

from kis_client import classify_session

MARKET_TZ = {
    "KR": ZoneInfo("Asia/Seoul"),
    "US": ZoneInfo("America/New_York"),
}

# Default watchlist for quick Render verification without API keys
DEFAULT_WATCHLIST = [
    {"market_code": "KR", "exchange": "KOSPI", "code": "005930", "ticker": "005930", "name": "삼성전자", "currency": "KRW", "yf_symbol": "005930.KS"},
    {"market_code": "KR", "exchange": "KOSPI", "code": "000660", "ticker": "000660", "name": "SK하이닉스", "currency": "KRW", "yf_symbol": "000660.KS"},
    {"market_code": "KR", "exchange": "KOSPI", "code": "035420", "ticker": "035420", "name": "NAVER", "currency": "KRW", "yf_symbol": "035420.KS"},
    {"market_code": "US", "exchange": "NASDAQ", "code": "AAPL", "ticker": "AAPL", "name": "Apple Inc.", "currency": "USD", "yf_symbol": "AAPL"},
    {"market_code": "US", "exchange": "NASDAQ", "code": "NVDA", "ticker": "NVDA", "name": "NVIDIA Corp.", "currency": "USD", "yf_symbol": "NVDA"},
    {"market_code": "US", "exchange": "NASDAQ", "code": "MSFT", "ticker": "MSFT", "name": "Microsoft Corp.", "currency": "USD", "yf_symbol": "MSFT"},
]

INDEX_SYMBOLS = {
    "KR": [("KS11", "^KS11"), ("KQ11", "^KQ11")],
    "US": [("IXIC", "^IXIC"), ("SPX", "^GSPC")],
}


def normalize_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalizes FinanceDataReader or yfinance DataFrame columns into:
    [trade_date, open, high, low, close, volume]
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["trade_date", "open", "high", "low", "close", "volume"])

    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]) for c in df.columns]

    lower_cols = {str(c).strip().lower() for c in df.columns}
    if "date" not in lower_cols and "datetime" not in lower_cols:
        df = df.reset_index()

    col_map = {}
    date_mapped = False
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ("date", "datetime") and not date_mapped:
            col_map[c] = "trade_date"
            date_mapped = True
        elif cl == "index" and not date_mapped:
            col_map[c] = "trade_date"
            date_mapped = True
        elif cl == "open":
            col_map[c] = "open"
        elif cl == "high":
            col_map[c] = "high"
        elif cl == "low":
            col_map[c] = "low"
        elif cl == "close":
            col_map[c] = "close"
        elif cl == "volume":
            col_map[c] = "volume"

    df = df.rename(columns=col_map)
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    required = ["trade_date", "open", "high", "low", "close", "volume"]
    if any(r not in df.columns for r in required):
        return pd.DataFrame(columns=required)

    out = df[required].copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce").dt.date
    for col in ["open", "high", "low", "close"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0).astype(int)
    out = out.dropna(subset=["trade_date", "close"])
    out = out.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
    return out


def fetch_daily_prices(symbol: str, market_code: str, days: int = 400, yf_symbol: str | None = None) -> pd.DataFrame:
    """
    Fetches daily OHLCV without API keys.
    Priority: FinanceDataReader -> yfinance fallback.
    """
    start_str = (date.today() - timedelta(days=days)).isoformat()
    end_str = date.today().isoformat()

    if HAS_FDR:
        try:
            raw = fdr.DataReader(symbol, start_str, end_str)
            df = normalize_ohlcv_df(raw)
            if not df.empty:
                return df
        except Exception:
            pass

    if HAS_YF:
        try:
            ticker_name = yf_symbol or (f"{symbol}.KS" if market_code == "KR" and symbol.isdigit() else symbol)
            raw = yf.Ticker(ticker_name).history(start=start_str, end=end_str, interval="1d", auto_adjust=False)
            df = normalize_ohlcv_df(raw)
            if not df.empty:
                return df
        except Exception:
            pass

    return pd.DataFrame(columns=["trade_date", "open", "high", "low", "close", "volume"])


def fetch_market_index(index_code: str, yf_symbol: str, days: int = 400) -> pd.DataFrame:
    start_str = (date.today() - timedelta(days=days)).isoformat()
    end_str = date.today().isoformat()

    if HAS_FDR:
        try:
            fdr_code = "S&P500" if index_code == "SPX" else index_code
            raw = fdr.DataReader(fdr_code, start_str, end_str)
            df = normalize_ohlcv_df(raw)
            if not df.empty:
                return df
        except Exception:
            pass

    if HAS_YF:
        try:
            raw = yf.Ticker(yf_symbol).history(start=start_str, end=end_str, interval="1d", auto_adjust=False)
            df = normalize_ohlcv_df(raw)
            if not df.empty:
                return df
        except Exception:
            pass

    return pd.DataFrame(columns=["trade_date", "open", "high", "low", "close", "volume"])


def fetch_hourly_prices(yf_symbol: str, market_code: str, period: str = "30d") -> pd.DataFrame:
    """
    Fetches 60-minute OHLCV via yfinance (no API key).
    Converts timestamps to exchange local timezone and marks REGULAR vs EXTENDED.
    """
    cols = ["bar_start_at", "session_type", "is_complete", "open", "high", "low", "close", "volume"]
    if not HAS_YF:
        return pd.DataFrame(columns=cols)

    try:
        raw = yf.Ticker(yf_symbol).history(period=period, interval="60m", auto_adjust=False)
        if raw is None or raw.empty:
            return pd.DataFrame(columns=cols)

        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(c[0]) for c in df.columns]
        df = df.reset_index()
        ts_col = df.columns[0]
        tz = MARKET_TZ[market_code]
        ts = pd.to_datetime(df[ts_col], errors="coerce")
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(tz)
        else:
            ts = ts.dt.tz_convert(tz)

        now_local = datetime.now(timezone.utc).astimezone(tz)
        out = pd.DataFrame({
            "bar_start_at": ts,
            "open": pd.to_numeric(df["Open"], errors="coerce"),
            "high": pd.to_numeric(df["High"], errors="coerce"),
            "low": pd.to_numeric(df["Low"], errors="coerce"),
            "close": pd.to_numeric(df["Close"], errors="coerce"),
            "volume": pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype(int),
        }).dropna(subset=["bar_start_at", "close"])

        out = out.sort_values("bar_start_at").drop_duplicates(subset=["bar_start_at"], keep="last").reset_index(drop=True)
        out["session_type"] = out["bar_start_at"].apply(lambda x: classify_session(x.to_pydatetime(), market_code))
        out["is_complete"] = (out["bar_start_at"] + pd.Timedelta(hours=1)) <= pd.Timestamp(now_local)
        return out[cols]
    except Exception:
        return pd.DataFrame(columns=cols)
