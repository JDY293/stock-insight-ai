from datetime import datetime, date
from enum import Enum
from sqlalchemy import (
    String, Boolean, Date, DateTime, Numeric, BigInteger, Integer,
    ForeignKey, UniqueConstraint, Index, JSON, Text, func, Enum as SAEnum
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class CollectionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    DELAYED = "DELAYED"
    NO_DATA = "NO_DATA"
    UNSUPPORTED = "UNSUPPORTED"


class MarketInfo(Base):
    __tablename__ = "market_info"
    code: Mapped[str] = mapped_column(String(8), primary_key=True)  # KR, US
    name: Mapped[str] = mapped_column(String(50))
    timezone: Mapped[str] = mapped_column(String(32))  # Asia/Seoul, America/New_York
    currency: Mapped[str] = mapped_column(String(8))


class StockInfo(Base):
    __tablename__ = "stock_info"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    market_code: Mapped[str] = mapped_column(ForeignKey("market_info.code"), index=True)
    exchange: Mapped[str] = mapped_column(String(20), index=True)
    code: Mapped[str] = mapped_column(String(20))
    ticker: Mapped[str] = mapped_column(String(20), index=True)
    name: Mapped[str] = mapped_column(String(120))
    currency: Mapped[str] = mapped_column(String(8))
    asset_type: Mapped[str] = mapped_column(String(20), default="COMMON")
    listing_status: Mapped[str] = mapped_column(String(20), default="LISTED")
    market_cap: Mapped[float | None] = mapped_column(Numeric(24, 2), nullable=True)
    listed_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    delisted_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    is_collection_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    __table_args__ = (
        UniqueConstraint("market_code", "exchange", "code", name="uq_stock_identity"),
    )


class StockDailyPrice(Base):
    __tablename__ = "stock_daily_price"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stock_info.id"))
    trade_date: Mapped[date] = mapped_column(Date)
    open: Mapped[float] = mapped_column(Numeric(18, 4))
    high: Mapped[float] = mapped_column(Numeric(18, 4))
    low: Mapped[float] = mapped_column(Numeric(18, 4))
    close: Mapped[float] = mapped_column(Numeric(18, 4))
    volume: Mapped[int] = mapped_column(BigInteger)
    turnover: Mapped[float | None] = mapped_column(Numeric(22, 4), nullable=True)
    quality_status: Mapped[CollectionStatus] = mapped_column(
        SAEnum(CollectionStatus), default=CollectionStatus.SUCCESS
    )
    __table_args__ = (
        UniqueConstraint("stock_id", "trade_date", name="uq_daily_stock_date"),
        Index("ix_daily_stock_date", "stock_id", "trade_date"),
    )


class StockHourlyPrice(Base):
    __tablename__ = "stock_hourly_price"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stock_info.id"))
    bar_start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    session_type: Mapped[str] = mapped_column(String(16), default="REGULAR")
    is_complete: Mapped[bool] = mapped_column(Boolean, default=True)
    open: Mapped[float] = mapped_column(Numeric(18, 4))
    high: Mapped[float] = mapped_column(Numeric(18, 4))
    low: Mapped[float] = mapped_column(Numeric(18, 4))
    close: Mapped[float] = mapped_column(Numeric(18, 4))
    volume: Mapped[int] = mapped_column(BigInteger)
    quality_status: Mapped[CollectionStatus] = mapped_column(
        SAEnum(CollectionStatus), default=CollectionStatus.SUCCESS
    )
    __table_args__ = (
        UniqueConstraint("stock_id", "bar_start_at", "session_type", name="uq_hourly_stock_bar"),
        Index("ix_hourly_stock_bar", "stock_id", "bar_start_at"),
    )


class MarketIndex(Base):
    __tablename__ = "market_index"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    market_code: Mapped[str] = mapped_column(ForeignKey("market_info.code"))
    index_code: Mapped[str] = mapped_column(String(20))
    trade_date: Mapped[date] = mapped_column(Date)
    close: Mapped[float] = mapped_column(Numeric(18, 4))
    change_pct: Mapped[float] = mapped_column(Numeric(10, 4))
    __table_args__ = (
        UniqueConstraint("index_code", "trade_date", name="uq_market_index_date"),
    )


class StockIndicator(Base):
    __tablename__ = "stock_indicator"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stock_info.id"))
    trade_date: Mapped[date] = mapped_column(Date)
    payload: Mapped[dict] = mapped_column(JSON)
    __table_args__ = (
        UniqueConstraint("stock_id", "trade_date", name="uq_indicator_stock_date"),
    )


class ModelVersion(Base):
    __tablename__ = "model_version"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    market_code: Mapped[str] = mapped_column(ForeignKey("market_info.code"))
    model_name: Mapped[str] = mapped_column(String(64))
    feature_set: Mapped[str] = mapped_column(String(32))  # DAILY_ONLY, DAILY_PLUS_HOURLY
    version: Mapped[str] = mapped_column(String(32), unique=True)
    metrics: Mapped[dict] = mapped_column(JSON)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)


class StockPrediction(Base):
    __tablename__ = "stock_prediction"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stock_info.id"), index=True)
    market_code: Mapped[str] = mapped_column(String(8), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_version.id"))
    as_of_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    base_close: Mapped[float] = mapped_column(Numeric(18, 4))
    prob_up: Mapped[float] = mapped_column(Numeric(6, 5))
    prob_flat: Mapped[float] = mapped_column(Numeric(6, 5))
    prob_down: Mapped[float] = mapped_column(Numeric(6, 5))
    data_freshness: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20))


class PredictionResult(Base):
    __tablename__ = "prediction_result"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("stock_prediction.id"), unique=True)
    evaluated_date: Mapped[date] = mapped_column(Date)
    actual_close: Mapped[float] = mapped_column(Numeric(18, 4))
    actual_return_pct: Mapped[float] = mapped_column(Numeric(10, 4))
    actual_direction: Mapped[str] = mapped_column(String(10))
    is_hit: Mapped[bool] = mapped_column(Boolean)


class AIReport(Base):
    __tablename__ = "ai_report"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stock_info.id"), index=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("stock_prediction.id"))
    data_as_of_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    model_version: Mapped[str] = mapped_column(String(32))
    llm_model: Mapped[str] = mapped_column(String(64))
    input_snapshot: Mapped[dict] = mapped_column(JSON)
    report_json: Mapped[dict] = mapped_column(JSON)
    __table_args__ = (
        UniqueConstraint("stock_id", "data_as_of_at", "model_version", name="uq_report_dedup"),
    )


class DataCollectionLog(Base):
    __tablename__ = "data_collection_log"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    market_code: Mapped[str] = mapped_column(String(8))
    job_type: Mapped[str] = mapped_column(String(40))
    stock_code: Mapped[str | None] = mapped_column(String(20), nullable=True)
    status: Mapped[CollectionStatus] = mapped_column(SAEnum(CollectionStatus))
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    records_saved: Mapped[int] = mapped_column(Integer, default=0)


class SystemSetting(Base):
    __tablename__ = "system_setting"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)
