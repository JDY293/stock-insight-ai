# STOCK INSIGHT AI (Flat Structure)

한국(KR)과 미국(US) 주식시장 종목 수집, 기술적 지표 계산, 머신러닝(XGBoost 등) 5거래일 방향 예측, 외부 LLM 분석 보고서를 지원하는 **평평한 단일 디렉터리 구조**의 개인용 AI 주식 분석 웹 앱(PWA)입니다.

## 파일 구조 (평평한 루트 구조)
- **Backend (Python / FastAPI / SQLAlchemy / Celery):**
  `config.py`, `database.py`, `models.py`, `schemas.py`, `indicators.py`, `kis_client.py`, `ml_pipeline.py`, `llm_adapter.py`, `tasks.py`, `main.py`
- **Frontend (빌드 없는 CDN 기반 다크모드 PWA — GitHub Pages 즉시 업로드 가능):**
  `index.html`, `style.css`, `app.js`, `manifest.json`, `service-worker.js`
- **Infra / Test / Docs:**
  `requirements.txt`, `Dockerfile`, `docker-compose.yml`, `.env.example`, `.gitignore`, `test_suite.py`, `README.md`

## 빠른 시작 (Docker)
1. `.env.example`을 복사해 `.env` 파일을 생성하고 `POSTGRES_PASSWORD`, `KIS_APP_KEY`, `KIS_APP_SECRET`, `LLM_API_KEY`를 입력합니다.
2. `docker compose up --build -d` 실행
3. API 문서(Swagger UI): `http://localhost:8000/docs`
4. 프론트엔드: 루트 파일을 GitHub Pages 또는 Cloudflare Pages에 그대로 업로드한 뒤, 앱 **설정** 탭에서 백엔드 API 서버 주소를 입력합니다.

## 검증 상태 (완료 보고서)
- **샌드박스 실행 통과 (VERIFIED):**
  - 전체 `.py` 파일 구문 검사 (`py_compile`)
  - `indicators.py` (17개 지표 계산 및 결측치 NaN 유지)
  - `kis_client.py` (분봉→60분봉 집계, 중복 제거, KR/US DST 서머타임 세션 구분, 미완성 봉 플래그)
  - `ml_pipeline.py` (5거래일 라벨링, Embargo=5 Walk-forward 누수 방지 검증, 확률 합계=1.0 정규화, Logistic Regression / Random Forest 검증 실행)
  - `llm_adapter.py` (`LLMReportSchema` 유효/무효 JSON 검증)
- **미검증 항목 (`NOT VERIFIED`):**
  - 실제 KIS Developers API 호출 및 계정별 호출 제한 확인
  - 실제 OpenAI LLM API 호출
  - `xgboost`, `fastapi`, `sqlalchemy`, `celery`, `postgresql`, `redis` 실서버 기동 테스트 (샌드박스 미설치 패키지)
  - 실제 모바일 브라우저 / PWA 설치 및 배포 환경(Cloudflare Pages / Docker 호스팅) 테스트
