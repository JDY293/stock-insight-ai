from typing import Literal, Optional, List
from pydantic import BaseModel, Field


class LLMReportSchema(BaseModel):
    stock_summary: str
    recent_price_flow: str
    technical_indicators_analysis: str
    relative_performance: str
    prediction_probabilities_note: str
    positive_factors: List[str]
    risk_factors: List[str]
    interpretation: str
    data_as_of: str
    limitations: str
    evidence_status: Literal["SUFFICIENT", "INSUFFICIENT_EVIDENCE"] = Field(
        description="입력 데이터만으로 근거가 부족하면 INSUFFICIENT_EVIDENCE 반환"
    )


class HealthResponse(BaseModel):
    status: str
    app: str
    env: str
    db_connected: bool
    redis_configured: bool
    kis_configured: bool
    llm_configured: bool
    fdr_available: bool = False
    yf_available: bool = False


class PredictionCreateResponse(BaseModel):
    symbol: str
    market_code: str
    prob_up: float
    prob_flat: float
    prob_down: float
    model_version: str
    status: str
    data_freshness: str
    message: Optional[str] = None
