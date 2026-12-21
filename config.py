import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _get_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def _get_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "STOCK INSIGHT AI")
    app_env: str = os.getenv("APP_ENV", "development")
    cors_origins: str = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5500")

    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://stock_user:CHANGE_ME@postgres:5432/stock_insight",
    )
    redis_url: str = os.getenv("REDIS_URL", "redis://redis:6379/0")

    # KIS Developers API (backend only)
    kis_app_key: str = os.getenv("KIS_APP_KEY", "")
    kis_app_secret: str = os.getenv("KIS_APP_SECRET", "")
    kis_base_url: str = os.getenv("KIS_BASE_URL", "https://openapi.koreainvestment.com:9443")
    kis_rate_limit_per_sec: float = _get_float("KIS_RATE_LIMIT_PER_SEC", 2.0)

    # LLM Adapter (backend only)
    llm_provider: str = os.getenv("LLM_PROVIDER", "openai")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_timeout_sec: int = _get_int("LLM_TIMEOUT_SEC", 30)

    # Prediction Policy
    prediction_horizon_days: int = _get_int("PREDICTION_HORIZON_DAYS", 5)
    prediction_up_threshold: float = _get_float("PREDICTION_UP_THRESHOLD", 1.0)
    prediction_down_threshold: float = _get_float("PREDICTION_DOWN_THRESHOLD", -1.0)


settings = Settings()
