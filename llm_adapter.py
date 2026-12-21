import json
import re
import time
from typing import Dict, Any, List
from pydantic import ValidationError

try:
    import httpx
except ImportError:
    httpx = None

from config import settings
from schemas import LLMReportSchema

SYSTEM_PROMPT = """
너는 금융 데이터 해석 보조 AI다.
규칙:
1. 주가를 직접 예측하거나 매수/매도 명령을 내리지 말고 제공된 JSON 내 ML 확률과 지표만 해석한다.
2. 입력 JSON에 없는 가격, 지표, 뉴스, 공시, 실적을 절대 만들어내지 않는다.
3. 근거가 부족하면 '확인 가능한 근거 부족'으로 작성하고 evidence_status를 INSUFFICIENT_EVIDENCE로 반환한다.
4. 반드시 지정된 JSON 스키마로만 응답한다.
""".strip()

DEFAULT_GEMINI_FALLBACKS = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
]


def validate_report_json(raw_text: str) -> LLMReportSchema:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    return LLMReportSchema.model_validate(parsed)


def _build_fallback_report(structured_input: Dict[str, Any], reason: str) -> LLMReportSchema:
    name = structured_input.get("name", structured_input.get("ticker", "N/A"))
    ticker = structured_input.get("ticker", "N/A")
    market = structured_input.get("market_code", "N/A")
    base_close = structured_input.get("base_close", 0.0)
    as_of = structured_input.get("as_of_at", "N/A")
    p_up = float(structured_input.get("prob_up", 0.0)) * 100.0
    p_flat = float(structured_input.get("prob_flat", 0.0)) * 100.0
    p_down = float(structured_input.get("prob_down", 0.0)) * 100.0
    model_ver = structured_input.get("model_version", "unknown")

    if p_up > p_down and p_up >= p_flat:
        bias = f"상승 확률({p_up:.1f}%)이 하락 확률({p_down:.1f}%)보다 높습니다."
    elif p_down > p_up and p_down >= p_flat:
        bias = f"하락 확률({p_down:.1f}%)이 상승 확률({p_up:.1f}%)보다 높습니다."
    else:
        bias = f"보합 확률({p_flat:.1f}%)이 우세하거나 상승·하락 확률이 유사합니다."

    return LLMReportSchema(
        stock_summary=f"{name} ({ticker}, {market}) 기준가 {base_close:,.2f} 데이터 기반 요약 보고서입니다. (외부 LLM 일시 지연으로 ML 예측치 기반 기본 요약 제공)",
        recent_price_flow="확인 가능한 근거 부족 (입력 스냅샷에 최근 일별 가격 흐름 데이터가 포함되지 않았습니다.)",
        technical_indicators_analysis="확인 가능한 근거 부족 (입력 스냅샷에 개별 기술지표 수치가 포함되지 않았습니다.)",
        relative_performance="확인 가능한 근거 부족 (지수 대비 상대강도 수치가 포함되지 않았습니다.)",
        prediction_probabilities_note=f"5거래일 예측 확률: 상승 {p_up:.1f}% / 보합 {p_flat:.1f}% / 하락 {p_down:.1f}% (모델: {model_ver})",
        positive_factors=[f"상승 확률 {p_up:.1f}% 반영"] if p_up >= 40.0 else ["확인 가능한 근거 부족"],
        risk_factors=[f"하락 확률 {p_down:.1f}% 반영", "외부 LLM 서버 일시 과부하(503)로 심층 문장 해석이 생략됨"],
        interpretation=f"현재 ML 모델 기준으로는 {bias} 다만 본 문서는 외부 LLM 장애 시 제공되는 기본 수치 요약이므로 차트와 지표를 함께 확인하세요.",
        data_as_of=str(as_of),
        limitations=f"LLM API 일시 오류({reason[:120]})로 인해 구조화 스냅샷 수치만 요약되었습니다.",
        evidence_status="INSUFFICIENT_EVIDENCE",
    )


class LLMAdapter:
    def __init__(self):
        self.provider = settings.llm_provider
        self.api_key = (settings.llm_api_key or "").strip()
        self.model = (settings.llm_model or "").strip().removeprefix("models/")
        self.base_url = (settings.llm_base_url or "").strip().rstrip("/")
        self.timeout = min(float(settings.llm_timeout_sec or 15), 12.0)

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    @property
    def _use_native_gemini(self) -> bool:
        return (
            "generativelanguage.googleapis.com" in self.base_url
            or self.model.startswith("gemini")
            or self.model.startswith("gemma")
            or self.api_key.startswith("AIza")
        )

    def _candidate_models(self) -> List[str]:
        candidates = []
        if self.model:
            candidates.append(self.model)
        for m in DEFAULT_GEMINI_FALLBACKS:
            if m not in candidates:
                candidates.append(m)
        return candidates

    def _call_gemini_native(self, user_prompt: str, model_name: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent"
        )
        if model_name.startswith("gemma"):
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": f"{SYSTEM_PROMPT}\n\n{user_prompt}"}],
                    }
                ],
                "generationConfig": {"temperature": 0.1},
            }
        else:
            payload = {
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            }

        resp = httpx.post(
            url,
            params={"key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        if not resp.is_success:
            raise RuntimeError(f"Gemini ({model_name}) HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai_compat(self, user_prompt: str) -> str:
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        if not resp.is_success:
            raise RuntimeError(f"OpenAI-compat HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json()["choices"][0]["message"]["content"]

    def generate_report(self, structured_input: Dict[str, Any], max_retries: int = 0) -> LLMReportSchema:
        if not self.is_configured:
            raise RuntimeError("LLM_API_KEY is not configured.")
        if httpx is None:
            raise RuntimeError("httpx package is required for live LLM API calls.")

        user_prompt = (
            "다음 구조화 JSON 데이터만을 근거로 분석 보고서를 JSON으로 작성해줘.\n"
            f"스키마 키: {list(LLMReportSchema.model_fields.keys())}\n"
            f"데이터:\n{json.dumps(structured_input, ensure_ascii=False)}"
        )

        last_err: Exception | None = None
        if self._use_native_gemini:
            for model_name in self._candidate_models():
                for attempt in range(max_retries + 1):
                    try:
                        content = self._call_gemini_native(user_prompt, model_name)
                        return validate_report_json(content)
                    except (ValidationError, json.JSONDecodeError, KeyError, IndexError, Exception) as exc:
                        last_err = exc
                        if attempt < max_retries and ("503" in str(exc) or "429" in str(exc)):
                            time.sleep(1.5)
        else:
            for attempt in range(max_retries + 1):
                try:
                    content = self._call_openai_compat(user_prompt)
                    return validate_report_json(content)
                except (ValidationError, json.JSONDecodeError, KeyError, IndexError, Exception) as exc:
                    last_err = exc
                    if attempt < max_retries:
                        time.sleep(1.5)

        return _build_fallback_report(structured_input, str(last_err or "unknown error"))
