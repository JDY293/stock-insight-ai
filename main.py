import re
from datetime import datetime, timezone
from typing import Optional
import numpy as np
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text

from config import settings
from database import get_db, init_db
from models import (
    MarketInfo, StockInfo, StockDailyPrice, StockHourlyPrice,
    MarketIndex, StockIndicator, StockPrediction, PredictionResult,
    AIReport, DataCollectionLog, ModelVersion, CollectionStatus
)
from schemas import HealthResponse
from kis_client import KISClient
from llm_adapter import LLMAdapter
from data_provider import (
    HAS_FDR, HAS_YF, DEFAULT_WATCHLIST, INDEX_SYMBOLS,
    fetch_daily_prices, fetch_market_index, fetch_hourly_prices
)
from indicators import compute_indicators, row_to_clean_dict
from ml_pipeline import DAILY_FEATURES, label_direction, build_models, _expand_proba, normalize_probs, evaluate_walk_forward

app = FastAPI(title="STOCK INSIGHT AI API", version="1.2.0")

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
        fdr_available=HAS_FDR,
        yf_available=HAS_YF,
    )


def _upsert_markets(db: Session):
    seeds = [
        ("KR", "대한민국 시장", "Asia/Seoul", "KRW"),
        ("US", "미국 시장", "America/New_York", "USD"),
    ]
    for code, name, tz, cur in seeds:
        if not db.query(MarketInfo).filter(MarketInfo.code == code).first():
            db.add(MarketInfo(code=code, name=name, timezone=tz, currency=cur))
    db.commit()


def _infer_symbol_meta(symbol: str) -> dict:
    raw = symbol.strip().upper()
    if raw.endswith(".KS"):
        clean = raw[:-3]
        return {
            "market_code": "KR", "exchange": "KOSPI", "code": clean,
            "ticker": clean, "name": clean, "currency": "KRW",
            "yf_symbol": raw, "fallback_yf_symbol": None,
        }
    if raw.endswith(".KQ"):
        clean = raw[:-3]
        return {
            "market_code": "KR", "exchange": "KOSDAQ", "code": clean,
            "ticker": clean, "name": clean, "currency": "KRW",
            "yf_symbol": raw, "fallback_yf_symbol": None,
        }
    if re.fullmatch(r"\d{6}", raw) or re.fullmatch(r"\d{4}[0-9A-Z]{2}", raw):
        return {
            "market_code": "KR", "exchange": "KOSPI", "code": raw,
            "ticker": raw, "name": raw, "currency": "KRW",
            "yf_symbol": f"{raw}.KS", "fallback_yf_symbol": f"{raw}.KQ",
        }
    return {
        "market_code": "US", "exchange": "US", "code": raw,
        "ticker": raw, "name": raw, "currency": "USD",
        "yf_symbol": raw, "fallback_yf_symbol": None,
    }


def _load_index_df_from_db(db: Session, market_code: str) -> Optional[pd.DataFrame]:
    idx_code = "KS11" if market_code == "KR" else "SPX"
    rows = (
        db.query(MarketIndex)
        .filter(MarketIndex.index_code == idx_code)
        .order_by(MarketIndex.trade_date.asc())
        .all()
    )
    if not rows:
        return None
    return pd.DataFrame([{"trade_date": r.trade_date, "close": float(r.close)} for r in rows])


def _sync_single_stock(db: Session, item: dict, index_df: Optional[pd.DataFrame] = None) -> tuple[Optional[StockInfo], dict]:
    mcode = item["market_code"]
    sym = item["ticker"]
    yf_sym = item["yf_symbol"]
    exchange = item["exchange"]

    daily_df = fetch_daily_prices(sym, mcode, days=420, yf_symbol=yf_sym)
    if daily_df.empty and item.get("fallback_yf_symbol"):
        alt_sym = item["fallback_yf_symbol"]
        daily_df = fetch_daily_prices(sym, mcode, days=420, yf_symbol=alt_sym)
        if not daily_df.empty:
            yf_sym = alt_sym
            exchange = "KOSDAQ"

    if daily_df.empty:
        db.add(DataCollectionLog(
            market_code=mcode, job_type="DAILY_PRICE", stock_code=sym,
            status=CollectionStatus.NO_DATA, message="No daily data from FDR/yfinance", records_saved=0
        ))
        db.commit()
        return None, {"ticker": sym, "status": "NO_DAILY_DATA", "daily_saved": 0, "hourly_saved": 0}

    stock = db.query(StockInfo).filter(
        StockInfo.market_code == mcode, StockInfo.code == item["code"]
    ).first()
    if not stock:
        stock = StockInfo(
            market_code=mcode, exchange=exchange, code=item["code"],
            ticker=sym, name=item["name"], currency=item["currency"],
            asset_type="COMMON", listing_status="LISTED", is_collection_enabled=True
        )
        db.add(stock)
        db.commit()
        db.refresh(stock)

    daily_saved = 0
    for _, row in daily_df.tail(260).iterrows():
        exists = db.query(StockDailyPrice).filter(
            StockDailyPrice.stock_id == stock.id, StockDailyPrice.trade_date == row["trade_date"]
        ).first()
        if not exists:
            db.add(StockDailyPrice(
                stock_id=stock.id, trade_date=row["trade_date"],
                open=float(row["open"]), high=float(row["high"]),
                low=float(row["low"]), close=float(row["close"]),
                volume=int(row["volume"]), quality_status=CollectionStatus.SUCCESS
            ))
            daily_saved += 1
    db.commit()

    hourly_df = fetch_hourly_prices(yf_sym, mcode, period="20d")
    hourly_saved = 0
    if not hourly_df.empty:
        for _, row in hourly_df.tail(120).iterrows():
            bar_dt = row["bar_start_at"].to_pydatetime()
            exists = db.query(StockHourlyPrice).filter(
                StockHourlyPrice.stock_id == stock.id,
                StockHourlyPrice.bar_start_at == bar_dt,
                StockHourlyPrice.session_type == row["session_type"],
            ).first()
            if not exists:
                db.add(StockHourlyPrice(
                    stock_id=stock.id, bar_start_at=bar_dt,
                    session_type=row["session_type"], is_complete=bool(row["is_complete"]),
                    open=float(row["open"]), high=float(row["high"]),
                    low=float(row["low"]), close=float(row["close"]),
                    volume=int(row["volume"]), quality_status=CollectionStatus.SUCCESS
                ))
                hourly_saved += 1
        db.commit()

    if index_df is None:
        index_df = _load_index_df_from_db(db, mcode)

    feat_df = compute_indicators(daily_df, index_df, hourly_df if not hourly_df.empty else None)
    for _, row in feat_df.tail(60).iterrows():
        exists = db.query(StockIndicator).filter(
            StockIndicator.stock_id == stock.id, StockIndicator.trade_date == row["trade_date"]
        ).first()
        if not exists:
            db.add(StockIndicator(
                stock_id=stock.id, trade_date=row["trade_date"], payload=row_to_clean_dict(row)
            ))
    db.commit()

    pred_status = "SKIPPED_INSUFFICIENT_DATA"
    work = feat_df.copy()
    work["target"] = label_direction(
        work["close"].astype(float),
        horizon=settings.prediction_horizon_days,
        up_threshold_pct=settings.prediction_up_threshold,
        down_threshold_pct=settings.prediction_down_threshold,
    )
    train_df = work.dropna(subset=DAILY_FEATURES + ["target"]).reset_index(drop=True)
    latest_row = work.dropna(subset=DAILY_FEATURES).tail(1)

    if len(train_df) >= 130 and not latest_row.empty and len(train_df["target"].unique()) >= 2:
        eval_res = evaluate_walk_forward(feat_df, DAILY_FEATURES, horizon=settings.prediction_horizon_days, train_window=90, test_window=20)
        chosen_name = "xgboost" if "xgboost" in eval_res and eval_res["xgboost"].get("status") == "OK" else "random_forest"
        metrics = eval_res.get(chosen_name, {})
        mv_version = f"{mcode}_{chosen_name}_{sym}_v1"
        mv = db.query(ModelVersion).filter(ModelVersion.version == mv_version).first()
        if not mv:
            mv = ModelVersion(
                market_code=mcode, model_name=chosen_name, feature_set="DAILY_ONLY",
                version=mv_version, metrics=metrics, is_active=True
            )
            db.add(mv)
            db.commit()
            db.refresh(mv)

        model = build_models()[chosen_name]
        model.fit(train_df[DAILY_FEATURES].astype(float), train_df["target"].astype(int).values)
        proba = _expand_proba(model, latest_row[DAILY_FEATURES].astype(float))[0]
        p_down, p_flat, p_up = normalize_probs(proba)

        as_of_dt = datetime.now(timezone.utc)
        db.add(StockPrediction(
            stock_id=stock.id, market_code=mcode, model_version_id=mv.id,
            as_of_at=as_of_dt, base_close=float(latest_row["close"].iloc[0]),
            prob_up=p_up, prob_flat=p_flat, prob_down=p_down,
            data_freshness="FRESH", status="ACTIVE"
        ))
        db.commit()
        pred_status = f"PREDICTED({chosen_name}: up={p_up:.3f})"

    db.add(DataCollectionLog(
        market_code=mcode, job_type="FULL_SYNC", stock_code=sym,
        status=CollectionStatus.SUCCESS,
        message=f"daily={daily_saved}, hourly={hourly_saved}, pred={pred_status}",
        records_saved=daily_saved + hourly_saved
    ))
    db.commit()
    return stock, {
        "ticker": sym, "daily_saved": daily_saved, "hourly_saved": hourly_saved, "prediction": pred_status
    }


@app.post("/api/system/sync")
def sync_free_market_data(db: Session = Depends(get_db)):
    if not HAS_FDR and not HAS_YF:
        raise HTTPException(
            status_code=503,
            detail="Neither finance-datareader nor yfinance is installed on the server.",
        )

    _upsert_markets(db)
    summary = {"indices_saved": 0, "stocks_synced": [], "errors": []}

    index_dfs = {}
    for market_code, pairs in INDEX_SYMBOLS.items():
        for idx_code, yf_sym in pairs:
            df = fetch_market_index(idx_code, yf_sym, days=360)
            if df.empty:
                summary["errors"].append(f"Index {idx_code}: NO_DATA")
                db.add(DataCollectionLog(
                    market_code=market_code, job_type="INDEX_DAILY", stock_code=idx_code,
                    status=CollectionStatus.NO_DATA, message="FDR/yfinance returned empty", records_saved=0
                ))
                continue
            df["change_pct"] = df["close"].pct_change() * 100.0
            saved = 0
            for _, row in df.tail(180).iterrows():
                exists = db.query(MarketIndex).filter(
                    MarketIndex.index_code == idx_code, MarketIndex.trade_date == row["trade_date"]
                ).first()
                if not exists:
                    chg = 0.0 if np.isnan(row["change_pct"]) else float(row["change_pct"])
                    db.add(MarketIndex(
                        market_code=market_code, index_code=idx_code,
                        trade_date=row["trade_date"], close=float(row["close"]), change_pct=round(chg, 4)
                    ))
                    saved += 1
            db.commit()
            summary["indices_saved"] += saved
            if idx_code in ("KS11", "SPX"):
                index_dfs[market_code] = df[["trade_date", "close"]].copy()

    for item in DEFAULT_WATCHLIST:
        sym = item["ticker"]
        try:
            stock, info = _sync_single_stock(db, item, index_dfs.get(item["market_code"]))
            if stock is None:
                summary["errors"].append(f"{sym}: NO_DAILY_DATA")
            else:
                summary["stocks_synced"].append(info)
        except Exception as exc:
            db.rollback()
            summary["errors"].append(f"{sym}: {type(exc).__name__}: {exc}")

    return {"status": "completed", "fdr_available": HAS_FDR, "yf_available": HAS_YF, **summary}


@app.get("/api/markets")
def list_markets(db: Session = Depends(get_db)):
    rows = db.query(MarketInfo).all()
    out = []
    for m in rows:
        latest_idx = (
            db.query(MarketIndex)
            .filter(MarketIndex.market_code == m.code)
            .order_by(MarketIndex.trade_date.desc())
            .first()
        )
        out.append({
            "code": m.code,
            "name": m.name,
            "timezone": m.timezone,
            "currency": m.currency,
            "latest_index": {
                "code": latest_idx.index_code,
                "date": latest_idx.trade_date.isoformat(),
                "close": float(latest_idx.close),
                "change_pct": float(latest_idx.change_pct),
            } if latest_idx else None,
        })
    return out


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
            "ticker": s.ticker, "code": s.code, "name": s.name,
            "market_code": s.market_code, "exchange": s.exchange,
            "currency": s.currency, "listing_status": s.listing_status,
        }
        for s in rows
    ]


def _get_or_fetch_stock(db: Session, symbol: str) -> StockInfo:
    norm = symbol.strip().upper()
    clean = norm[:-3] if norm.endswith((".KS", ".KQ")) else norm

    s = (
        db.query(StockInfo)
        .filter((StockInfo.ticker == clean) | (StockInfo.code == clean))
        .first()
    )
    if s:
        return s

    if not HAS_FDR and not HAS_YF:
        raise HTTPException(status_code=404, detail=f"Stock '{symbol}' not found.")

    _upsert_markets(db)
    meta = _infer_symbol_meta(symbol)
    try:
        stock, _ = _sync_single_stock(db, meta)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to fetch '{symbol}': {type(exc).__name__}: {exc}")

    if not stock:
        raise HTTPException(status_code=404, detail=f"Stock '{symbol}' not found in DB or FDR/yfinance.")
    return stock


@app.get("/api/stocks/{symbol}")
def get_stock(symbol: str, db: Session = Depends(get_db)):
    s = _get_or_fetch_stock(db, symbol)
    return {
        "ticker": s.ticker, "code": s.code, "name": s.name,
        "market_code": s.market_code, "exchange": s.exchange,
        "currency": s.currency, "listing_status": s.listing_status,
        "is_collection_enabled": s.is_collection_enabled,
    }


@app.get("/api/stocks/{symbol}/prices/daily")
def get_daily_prices(symbol: str, limit: int = Query(120, ge=1, le=1000), db: Session = Depends(get_db)):
    s = _get_or_fetch_stock(db, symbol)
    rows = (
        db.query(StockDailyPrice)
        .filter(StockDailyPrice.stock_id == s.id)
        .order_by(StockDailyPrice.trade_date.desc())
        .limit(limit).all()
    )
    rows.reverse()
    return [
        {
            "time": r.trade_date.isoformat(),
            "open": float(r.open), "high": float(r.high),
            "low": float(r.low), "close": float(r.close),
            "volume": int(r.volume), "quality_status": r.quality_status.value,
        }
        for r in rows
    ]


@app.get("/api/stocks/{symbol}/prices/hourly")
def get_hourly_prices(symbol: str, limit: int = Query(120, ge=1, le=1000), db: Session = Depends(get_db)):
    s = _get_or_fetch_stock(db, symbol)
    rows = (
        db.query(StockHourlyPrice)
        .filter(StockHourlyPrice.stock_id == s.id)
        .order_by(StockHourlyPrice.bar_start_at.desc())
        .limit(limit).all()
    )
    rows.reverse()
    return [
        {
            "time": r.bar_start_at.isoformat(),
            "session_type": r.session_type, "is_complete": r.is_complete,
            "open": float(r.open), "high": float(r.high),
            "low": float(r.low), "close": float(r.close),
            "volume": int(r.volume), "quality_status": r.quality_status.value,
        }
        for r in rows
    ]


@app.get("/api/stocks/{symbol}/indicators")
def get_indicators(symbol: str, limit: int = Query(60, ge=1, le=500), db: Session = Depends(get_db)):
    s = _get_or_fetch_stock(db, symbol)
    rows = (
        db.query(StockIndicator)
        .filter(StockIndicator.stock_id == s.id)
        .order_by(StockIndicator.trade_date.desc())
        .limit(limit).all()
    )
    rows.reverse()
    return [{"trade_date": r.trade_date.isoformat(), **r.payload} for r in rows]


@app.get("/api/stocks/{symbol}/prediction")
def get_latest_prediction(symbol: str, db: Session = Depends(get_db)):
    s = _get_or_fetch_stock(db, symbol)
    p = (
        db.query(StockPrediction)
        .filter(StockPrediction.stock_id == s.id)
        .order_by(StockPrediction.as_of_at.desc())
        .first()
    )
    if not p:
        raise HTTPException(status_code=404, detail="No prediction available yet for this symbol.")
    return {
        "ticker": s.ticker, "market_code": p.market_code,
        "as_of_at": p.as_of_at.isoformat(), "base_close": float(p.base_close),
        "prob_up": float(p.prob_up), "prob_flat": float(p.prob_flat),
        "prob_down": float(p.prob_down), "data_freshness": p.data_freshness,
        "status": p.status,
    }


@app.post("/api/stocks/{symbol}/prediction")
def create_prediction(symbol: str, db: Session = Depends(get_db)):
    _ = _get_or_fetch_stock(db, symbol)
    raise HTTPException(
        status_code=503,
        detail="Use POST /api/system/sync to collect real data and generate predictions.",
    )


@app.post("/api/stocks/{symbol}/report")
def generate_ai_report(symbol: str, db: Session = Depends(get_db)):
    s = _get_or_fetch_stock(db, symbol)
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
        "ticker": s.ticker, "name": s.name, "market_code": s.market_code,
        "as_of_at": p.as_of_at.isoformat(), "base_close": float(p.base_close),
        "prob_up": float(p.prob_up), "prob_flat": float(p.prob_flat),
        "prob_down": float(p.prob_down), "model_version": mv.version if mv else "unknown",
    }
    report = llm_adapter.generate_report(snapshot)
    row = AIReport(
        stock_id=s.id, prediction_id=p.id, data_as_of_at=p.as_of_at,
        model_version=mv.version if mv else "unknown", llm_model=llm_adapter.model,
        input_snapshot=snapshot, report_json=report.model_dump(),
    )
    db.add(row)
    db.commit()
    return {"deduplicated": False, "report": report.model_dump(), "generated_at": datetime.now(timezone.utc).isoformat()}


@app.get("/api/stocks/{symbol}/reports")
def list_reports(symbol: str, limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    s = _get_or_fetch_stock(db, symbol)
    rows = (
        db.query(AIReport)
        .filter(AIReport.stock_id == s.id)
        .order_by(AIReport.data_as_of_at.desc())
        .limit(limit).all()
    )
    return [
        {
            "id": r.id, "data_as_of_at": r.data_as_of_at.isoformat(),
            "model_version": r.model_version, "llm_model": r.llm_model,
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
            "ticker": s.ticker, "name": s.name, "market_code": s.market_code,
            "exchange": s.exchange, "prob_up": float(p.prob_up),
            "prob_flat": float(p.prob_flat), "prob_down": float(p.prob_down),
            "data_freshness": p.data_freshness, "status": p.status,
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
        .limit(limit).all()
    )
    return [
        {
            "ticker": s.ticker, "market_code": s.market_code,
            "as_of_at": p.as_of_at.isoformat(), "evaluated_date": r.evaluated_date.isoformat(),
            "actual_return_pct": float(r.actual_return_pct),
            "actual_direction": r.actual_direction, "is_hit": r.is_hit,
        }
        for r, p, s in rows
    ]


@app.get("/api/performance")
def model_performance(db: Session = Depends(get_db)):
    models = db.query(ModelVersion).all()
    return [
        {
            "market_code": m.market_code, "model_name": m.model_name,
            "feature_set": m.feature_set, "version": m.version,
            "is_active": m.is_active, "metrics": m.metrics,
        }
        for m in models
    ]


@app.get("/api/system/data-status")
def data_status(db: Session = Depends(get_db)):
    counts = {}
    for st in CollectionStatus:
        counts[st.value] = db.query(DataCollectionLog).filter(DataCollectionLog.status == st).count()
    return {
        "collection_counts": counts,
        "kis_configured": kis_client.is_configured,
        "fdr_available": HAS_FDR,
        "yf_available": HAS_YF,
    }


@app.get("/api/system/collection-status")
def collection_status(limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    rows = db.query(DataCollectionLog).order_by(DataCollectionLog.id.desc()).limit(limit).all()
    return [
        {
            "market_code": r.market_code, "job_type": r.job_type,
            "stock_code": r.stock_code, "status": r.status.value,
            "message": r.message, "records_saved": r.records_saved,
        }
        for r in rows
    ]
