import time
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo
import pandas as pd

try:
    import httpx
except ImportError:
    httpx = None

from config import settings


MARKET_TZ = {
    "KR": ZoneInfo("Asia/Seoul"),
    "US": ZoneInfo("America/New_York"),
}

REGULAR_HOURS = {
    "KR": (dtime(9, 0), dtime(15, 30)),
    "US": (dtime(9, 30), dtime(16, 0)),
}


def classify_session(dt_aware: datetime, market_code: str) -> str:
    tz = MARKET_TZ[market_code]
    local_dt = dt_aware.astimezone(tz)
    t = local_dt.time()
    start, end = REGULAR_HOURS[market_code]
    return "REGULAR" if (start <= t < end) else "EXTENDED"


def aggregate_minutes_to_hourly(
    minute_df: pd.DataFrame,
    market_code: str,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """
    Converts minute bars into DST-aware 60-minute bars.
    - Separates REGULAR vs EXTENDED sessions
    - Removes duplicate timestamps
    - Flags incomplete current hour bar with is_complete=False
    """
    if minute_df.empty:
        return pd.DataFrame(
            columns=["bar_start_at", "session_type", "is_complete", "open", "high", "low", "close", "volume"]
        )

    tz = MARKET_TZ[market_code]
    df = minute_df.copy()
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(tz)
    else:
        ts = ts.dt.tz_convert(tz)

    df["local_ts"] = ts
    df = df.sort_values("local_ts").drop_duplicates(subset=["local_ts"], keep="last")
    df["session_type"] = df["local_ts"].apply(lambda x: classify_session(x.to_pydatetime(), market_code))
    df["bar_start_at"] = df["local_ts"].dt.floor("h")

    agg = (
        df.groupby(["bar_start_at", "session_type"], as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .sort_values("bar_start_at")
        .reset_index(drop=True)
    )

    if now_utc is not None:
        now_local = now_utc.astimezone(tz)
        agg["is_complete"] = (agg["bar_start_at"] + pd.Timedelta(hours=1)) <= pd.Timestamp(now_local)
    else:
        agg["is_complete"] = True

    return agg[["bar_start_at", "session_type", "is_complete", "open", "high", "low", "close", "volume"]]


class KISClient:
    """
    Korea Investment & Securities (KIS) Developers API client.
    Docs: https://apiportal.koreainvestment.com/
    NOTE: Exact TR_IDs and rate limits must be verified on your own KIS account.
    """

    def __init__(self):
        self.base_url = settings.kis_base_url.rstrip("/")
        self.app_key = settings.kis_app_key
        self.app_secret = settings.kis_app_secret
        self.min_interval = 1.0 / max(settings.kis_rate_limit_per_sec, 0.1)
        self._last_call = 0.0
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self.app_key and self.app_secret)

    def _throttle(self) -> None:
        elapsed = time.time() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.time()

    def ensure_token(self) -> str:
        if not self.is_configured:
            raise RuntimeError("KIS API credentials (KIS_APP_KEY, KIS_APP_SECRET) are not configured.")
        if httpx is None:
            raise RuntimeError("httpx package is required for live KIS API calls.")
        if self._access_token and time.time() < self._token_expires_at - 60:
            return self._access_token

        self._throttle()
        resp = httpx.post(
            f"{self.base_url}/oauth2/tokenP",
            json={
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
            },
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        self._access_token = data["access_token"]
        expires_in = int(data.get("expires_in", 86400))
        self._token_expires_at = time.time() + expires_in
        return self._access_token

    def fetch_kr_daily_prices(self, symbol: str, start_date: str, end_date: str) -> dict:
        token = self.ensure_token()
        self._throttle()
        headers = {
            "authorization": f"Bearer {token}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": "FHKST03010100",
        }
        params = {
            "FID_COND_MRKT_DIV_CODE": "J",
            "FID_INPUT_ISCD": symbol,
            "FID_INPUT_DATE_1": start_date,
            "FID_INPUT_DATE_2": end_date,
            "FID_PERIOD_DIV_CODE": "D",
            "FID_ORG_ADJ_PRC": "0",
        }
        resp = httpx.get(
            f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice",
            headers=headers,
            params=params,
            timeout=20.0,
        )
        resp.raise_for_status()
        return resp.json()
