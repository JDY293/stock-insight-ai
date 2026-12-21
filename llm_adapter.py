import json
from typing import Dict, Any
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


def validate_report_json(raw_text: str) -> LLMReportSchema:
    parsed = json.loads(raw_text)
    return LLMReportSchema.model_validate(parsed)


class LLMAdapter:
    def __init__(self):
        self.provider = settings.llm_provider
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model
        self.base_url = settings.llm_base_url.rstrip("/")
        self.timeout = settings.llm_timeout_sec

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate_report(self, structured_input: Dict[str, Any], max_retries: int = 2) -> LLMReportSchema:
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
        for _ in range(max_retries + 1):
            try:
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
                    timeout=float(self.timeout),
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                return validate_report_json(content)
            except (ValidationError, json.JSONDecodeError, Exception) as exc:
                last_err = exc
        raise RuntimeError(f"LLM report generation failed after retries: {last_err}")
