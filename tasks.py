try:
    from celery import Celery
    from celery.schedules import crontab
except ImportError:
    Celery = None
    crontab = None

from config import settings

if Celery is not None:
    celery_app = Celery("stock_insight_ai", broker=settings.redis_url, backend=settings.redis_url)
    celery_app.conf.update(
        timezone="UTC",
        enable_utc=True,
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        beat_schedule={
            # KR market hourly collection check (UTC 00:00~06:00 ~= KST 09:00~15:00)
            "collect-kr-hourly": {
                "task": "tasks.collect_market_hourly",
                "schedule": crontab(minute=5, hour="0-6", day_of_week="1-5"),
                "args": ("KR",),
            },
            # US market hourly collection check (covers both EST/EDT; runtime filters via America/New_York)
            "collect-us-hourly": {
                "task": "tasks.collect_market_hourly",
                "schedule": crontab(minute=10, hour="13-21", day_of_week="1-5"),
                "args": ("US",),
            },
            # Daily close collection
            "collect-kr-daily": {
                "task": "tasks.collect_market_daily",
                "schedule": crontab(minute=0, hour=7, day_of_week="1-5"),
                "args": ("KR",),
            },
            "collect-us-daily": {
                "task": "tasks.collect_market_daily",
                "schedule": crontab(minute=30, hour=21, day_of_week="1-5"),
                "args": ("US",),
            },
        },
    )

    @celery_app.task(name="tasks.collect_market_hourly", bind=True, max_retries=3)
    def collect_market_hourly(self, market_code: str):
        # Actual KIS API calls require verified credentials & TR limits.
        return {"market": market_code, "status": "PENDING_KIS_VERIFICATION"}

    @celery_app.task(name="tasks.collect_market_daily", bind=True, max_retries=3)
    def collect_market_daily(self, market_code: str):
        return {"market": market_code, "status": "PENDING_KIS_VERIFICATION"}
else:
    celery_app = None
