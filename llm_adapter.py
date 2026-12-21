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
    "gemini-flash-latest",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]


def validate_report_json(raw_text: str) -> LLMReportSchema:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    return LLMReportSchema.model_validate(parsed)


class LLMAdapter:
    def __init__(self):
        self.provider = settings.llm_provider
        self.api_key = (settings.llm_api_key or "").strip()
        self.model = (settings.llm_model or "").strip().removeprefix("models/")
        self.base_url = (settings.llm_base_url or "").strip().rstrip("/")
        self.timeout = settings.llm_timeout_sec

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
            timeout=float(self.timeout),
        )
        if not resp.is_success:
            raise RuntimeError(f"Gemini ({model_name}) HTTP {resp.status_code}: {resp.text[:300]}")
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
            timeout=float(self.timeout),
        )
        if not resp.is_success:
            raise RuntimeError(f"OpenAI-compat HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()["choices"][0]["message"]["content"]

    def generate_report(self, structured_input: Dict[str, Any], max_retries: int = 1) -> LLMReportSchema:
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
                            time.sleep(2.0)
        else:
            for attempt in range(max_retries + 1):
                try:
                    content = self._call_openai_compat(user_prompt)
                    return validate_report_json(content)
                except (ValidationError, json.JSONDecodeError, KeyError, IndexError, Exception) as exc:
                    last_err = exc
                    if attempt < max_retries:
                        time.sleep(2.0)

        raise RuntimeError(f"LLM report generation failed after retries: {last_err}")
