from datetime import datetime, timezone
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text

from config import settings
from database import get_db, init_db
from models import (
    MarketInfo, StockInfo, StockDailyPrice, StockHourlyPrice,
    StockIndicator, StockPrediction, PredictionResult, AIReport,
    DataCollectionLog, ModelVersion, CollectionStatus
)
from schemas import HealthResponse
from kis_client import KISClient
from llm_adapter import LLMAdapter

app = FastAPI(title="STOCK INSIGHT AI API", version="1.0.0")

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

kis_client = KISClient()
llm_adapter = LLMAdapter()


@app.on_event("startup")
def on_startup():
    try:
        init_db()
    except Exception:
        # Allows health endpoint to report db_connected=False if DB is not yet running
        pass


@app.get("/api/system/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)):
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app=settings.app_name,
        env=settings.app_env,
        db_connected=db_ok,
        redis_configured=bool(settings.redis_url),
        kis_configured=kis_client.is_configured,
        llm_configured=llm_adapter.is_configured,
    )


@app.get("/api/markets")
def list_markets(db: Session = Depends(get_db)):
    rows = db.query(MarketInfo).all()
    return [{"code": m.code, "name": m.name, "timezone": m.timezone, "currency": m.currency} for m in rows]


@app.get("/api/stocks")
def list_stocks(
    market: Optional[str] = None,
    exchange: Optional[str] = None,
    q: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    query = db.query(StockInfo)
    if market:
        query = query.filter(StockInfo.market_code == market.upper())
    if exchange:
        query = query.filter(StockInfo.exchange == exchange.upper())
    if q:
        like = f"%{q}%"
        query = query.filter((StockInfo.name.ilike(like)) | (StockInfo.ticker.ilike(like)))
    rows = query.limit(limit).all()
    return [
        {
            "ticker": s.ticker,
            "code": s.code,
            "name": s.name,
            "market_code": s.market_code,
            "exchange": s.exchange,
            "currency": s.currency,
            "listing_status": s.listing_status,
        }
        for s in rows
    ]


def _get_stock_or_404(db: Session, symbol: str) -> StockInfo:
    s = (
        db.query(StockInfo)
        .filter((StockInfo.ticker == symbol.upper()) | (StockInfo.code == symbol.upper()))
        .first()
    )
    if not s:
        raise HTTPException(status_code=404, detail=f"Stock '{symbol}' not found.")
    return s


@app.get("/api/stocks/{symbol}")
def get_stock(symbol: str, db: Session = Depends(get_db)):
    s = _get_stock_or_404(db, symbol)
    return {
        "ticker": s.ticker,
        "code": s.code,
        "name": s.name,
        "market_code": s.market_code,
        "exchange": s.exchange,
        "currency": s.currency,
        "listing_status": s.listing_status,
        "is_collection_enabled": s.is_collection_enabled,
    }


@app.get("/api/stocks/{symbol}/prices/daily")
def get_daily_prices(symbol: str, limit: int = Query(120, ge=1, le=1000), db: Session = Depends(get_db)):
    s = _get_stock_or_404(db, symbol)
    rows = (
        db.query(StockDailyPrice)
        .filter(StockDailyPrice.stock_id == s.id)
        .order_by(StockDailyPrice.trade_date.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()
    return [
        {
            "time": r.trade_date.isoformat(),
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "close": float(r.close),
            "volume": int(r.volume),
            "quality_status": r.quality_status.value,
        }
        for r in rows
    ]


@app.get("/api/stocks/{symbol}/prices/hourly")
def get_hourly_prices(symbol: str, limit: int = Query(120, ge=1, le=1000), db: Session = Depends(get_db)):
    s = _get_stock_or_404(db, symbol)
    rows = (
        db.query(StockHourlyPrice)
        .filter(StockHourlyPrice.stock_id == s.id)
        .order_by(StockHourlyPrice.bar_start_at.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()
    return [
        {
            "time": r.bar_start_at.isoformat(),
            "session_type": r.session_type,
            "is_complete": r.is_complete,
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "close": float(r.close),
            "volume": int(r.volume),
            "quality_status": r.quality_status.value,
        }
        for r in rows
    ]


@app.get("/api/stocks/{symbol}/indicators")
def get_indicators(symbol: str, limit: int = Query(60, ge=1, le=500), db: Session = Depends(get_db)):
    s = _get_stock_or_404(db, symbol)
    rows = (
        db.query(StockIndicator)
        .filter(StockIndicator.stock_id == s.id)
        .order_by(StockIndicator.trade_date.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()
    return [{"trade_date": r.trade_date.isoformat(), **r.payload} for r in rows]


@app.get("/api/stocks/{symbol}/prediction")
def get_latest_prediction(symbol: str, db: Session = Depends(get_db)):
    s = _get_stock_or_404(db, symbol)
    p = (
        db.query(StockPrediction)
        .filter(StockPrediction.stock_id == s.id)
        .order_by(StockPrediction.as_of_at.desc())
        .first()
    )
    if not p:
        raise HTTPException(status_code=404, detail="No prediction available yet for this symbol.")
    return {
        "ticker": s.ticker,
        "market_code": p.market_code,
        "as_of_at": p.as_of_at.isoformat(),
        "base_close": float(p.base_close),
        "prob_up": float(p.prob_up),
        "prob_flat": float(p.prob_flat),
        "prob_down": float(p.prob_down),
        "data_freshness": p.data_freshness,
        "status": p.status,
    }


@app.post("/api/stocks/{symbol}/prediction")
def create_prediction(symbol: str, db: Session = Depends(get_db)):
    _ = _get_stock_or_404(db, symbol)
    raise HTTPException(
        status_code=503,
        detail="Live prediction requires trained ModelVersion and collected market data. No mock prediction is returned.",
    )


@app.post("/api/stocks/{symbol}/report")
def generate_ai_report(symbol: str, db: Session = Depends(get_db)):
    s = _get_stock_or_404(db, symbol)
    if not llm_adapter.is_configured:
        raise HTTPException(status_code=503, detail="LLM_API_KEY is not configured on backend.")
    p = (
        db.query(StockPrediction)
        .filter(StockPrediction.stock_id == s.id)
        .order_by(StockPrediction.as_of_at.desc())
        .first()
    )
    if not p:
        raise HTTPException(status_code=400, detail="Prediction data is required before generating AI report.")
    existing = (
        db.query(AIReport)
        .filter(AIReport.stock_id == s.id, AIReport.data_as_of_at == p.as_of_at)
        .first()
    )
    if existing:
        return {"deduplicated": True, "report": existing.report_json, "created_at": existing.created_at.isoformat()}

    mv = db.query(ModelVersion).filter(ModelVersion.id == p.model_version_id).first()
    snapshot = {
        "ticker": s.ticker,
        "name": s.name,
        "market_code": s.market_code,
        "as_of_at": p.as_of_at.isoformat(),
        "base_close": float(p.base_close),
        "prob_up": float(p.prob_up),
        "prob_flat": float(p.prob_flat),
        "prob_down": float(p.prob_down),
        "model_version": mv.version if mv else "unknown",
    }
    report = llm_adapter.generate_report(snapshot)
    row = AIReport(
        stock_id=s.id,
        prediction_id=p.id,
        data_as_of_at=p.as_of_at,
        model_version=mv.version if mv else "unknown",
        llm_model=llm_adapter.model,
        input_snapshot=snapshot,
        report_json=report.model_dump(),
    )
    db.add(row)
    db.commit()
    return {"deduplicated": False, "report": report.model_dump(), "generated_at": datetime.now(timezone.utc).isoformat()}


@app.get("/api/stocks/{symbol}/reports")
def list_reports(symbol: str, limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    s = _get_stock_or_404(db, symbol)
    rows = (
        db.query(AIReport)
        .filter(AIReport.stock_id == s.id)
        .order_by(AIReport.data_as_of_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "data_as_of_at": r.data_as_of_at.isoformat(),
            "model_version": r.model_version,
            "llm_model": r.llm_model,
            "report": r.report_json,
        }
        for r in rows
    ]


@app.get("/api/screener")
def screener(
    market: Optional[str] = None,
    exchange: Optional[str] = None,
    min_prob_up: Optional[float] = None,
    sort_by: str = Query("prob_up_desc"),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    q = db.query(StockPrediction, StockInfo).join(StockInfo, StockPrediction.stock_id == StockInfo.id)
    if market:
        q = q.filter(StockInfo.market_code == market.upper())
    if exchange:
        q = q.filter(StockInfo.exchange == exchange.upper())
    if min_prob_up is not None:
        q = q.filter(StockPrediction.prob_up >= min_prob_up)
    if sort_by == "prob_down_desc":
        q = q.order_by(StockPrediction.prob_down.desc())
    else:
        q = q.order_by(StockPrediction.prob_up.desc())
    items = q.limit(limit).all()
    return [
        {
            "ticker": s.ticker,
            "name": s.name,
            "market_code": s.market_code,
            "exchange": s.exchange,
            "prob_up": float(p.prob_up),
            "prob_flat": float(p.prob_flat),
            "prob_down": float(p.prob_down),
            "data_freshness": p.data_freshness,
            "status": p.status,
            "as_of_at": p.as_of_at.isoformat(),
        }
        for p, s in items
    ]


@app.get("/api/predictions/history")
def prediction_history(limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    rows = (
        db.query(PredictionResult, StockPrediction, StockInfo)
        .join(StockPrediction, PredictionResult.prediction_id == StockPrediction.id)
        .join(StockInfo, StockPrediction.stock_id == StockInfo.id)
        .order_by(PredictionResult.evaluated_date.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "ticker": s.ticker,
            "market_code": s.market_code,
            "as_of_at": p.as_of_at.isoformat(),
            "evaluated_date": r.evaluated_date.isoformat(),
            "actual_return_pct": float(r.actual_return_pct),
            "actual_direction": r.actual_direction,
            "is_hit": r.is_hit,
        }
        for r, p, s in rows
    ]


@app.get("/api/performance")
def model_performance(db: Session = Depends(get_db)):
    models = db.query(ModelVersion).all()
    return [
        {
            "market_code": m.market_code,
            "model_name": m.model_name,
            "feature_set": m.feature_set,
            "version": m.version,
            "is_active": m.is_active,
            "metrics": m.metrics,
        }
        for m in models
    ]


@app.get("/api/system/data-status")
def data_status(db: Session = Depends(get_db)):
    counts = {}
    for st in CollectionStatus:
        counts[st.value] = db.query(DataCollectionLog).filter(DataCollectionLog.status == st).count()
    return {"collection_counts": counts, "kis_configured": kis_client.is_configured}


@app.get("/api/system/collection-status")
def collection_status(limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    rows = db.query(DataCollectionLog).order_by(DataCollectionLog.id.desc()).limit(limit).all()
    return [
        {
            "market_code": r.market_code,
            "job_type": r.job_type,
            "stock_code": r.stock_code,
            "status": r.status.value,
            "message": r.message,
            "records_saved": r.records_saved,
        }
        for r in rows
    ]
