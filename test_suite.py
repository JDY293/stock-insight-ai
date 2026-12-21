import json
import unittest
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from indicators import compute_indicators, INDICATOR_COLUMNS, row_to_clean_dict
from kis_client import aggregate_minutes_to_hourly, classify_session
from ml_pipeline import label_direction, walk_forward_splits, normalize_probs, evaluate_walk_forward, DAILY_FEATURES
from llm_adapter import validate_report_json


def _make_sample_daily(n=220, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    rets = rng.normal(0.0008, 0.018, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    high = close * (1.0 + rng.uniform(0.001, 0.02, size=n))
    low = close * (1.0 - rng.uniform(0.001, 0.02, size=n))
    open_ = close * (1.0 + rng.normal(0.0, 0.005, size=n))
    vol = rng.integers(100_000, 1_000_000, size=n)
    return pd.DataFrame({
        "trade_date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol
    })


class TestStockInsightCore(unittest.TestCase):
    def test_indicators_all_columns_and_nan_handling(self):
        daily = _make_sample_daily(100)
        mkt = _make_sample_daily(100, seed=7)[["trade_date", "close"]]
        out = compute_indicators(daily, mkt)
        for col in INDICATOR_COLUMNS:
            self.assertIn(col, out.columns)
        # Early rows must remain NaN (no silent zero-fill)
        self.assertTrue(pd.isna(out.loc[0, "sma_20"]))
        self.assertTrue(pd.isna(out.loc[10, "sma_60"]))
        self.assertTrue(pd.isna(out.loc[5, "rsi_14"]))
        # Late row should have valid values
        clean = row_to_clean_dict(out.iloc[-1])
        self.assertIsNotNone(clean["sma_60"])
        self.assertIsNotNone(clean["rsi_14"])
        self.assertGreaterEqual(clean["rsi_14"], 0.0)
        self.assertLessEqual(clean["rsi_14"], 100.0)

    def test_hourly_bar_aggregation_and_dst(self):
        # US DST check: July (EDT, UTC-4) vs Jan (EST, UTC-5)
        dt_summer = datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc)  # 10:00 EDT (REGULAR)
        dt_winter = datetime(2026, 1, 15, 14, 0, tzinfo=timezone.utc)  # 09:00 EST (EXTENDED pre-market)
        self.assertEqual(classify_session(dt_summer, "US"), "REGULAR")
        self.assertEqual(classify_session(dt_winter, "US"), "EXTENDED")

        mins = pd.DataFrame({
            "timestamp": [
                "2026-12-21T09:05:00+09:00",
                "2026-12-21T09:30:00+09:00",
                "2026-12-21T09:30:00+09:00",  # duplicate
                "2026-12-21T10:15:00+09:00",
            ],
            "open": [100, 102, 103, 105],
            "high": [103, 106, 107, 108],
            "low": [99, 101, 102, 104],
            "close": [102, 105, 106, 107],
            "volume": [10, 20, 25, 30],
        })
        now_utc = datetime(2026, 12, 21, 1, 30, tzinfo=timezone.utc)  # 10:30 KST
        bars = aggregate_minutes_to_hourly(mins, "KR", now_utc=now_utc)
        self.assertEqual(len(bars), 2)
        self.assertTrue(bool(bars.loc[0, "is_complete"]))
        self.assertFalse(bool(bars.loc[1, "is_complete"]))
        # Duplicate 09:30 replaced with keep='last' => volume 10 + 25 = 35
        self.assertEqual(int(bars.loc[0, "volume"]), 35)

    def test_walk_forward_embargo_no_leakage(self):
        splits = list(walk_forward_splits(200, train_window=100, test_window=20, embargo=5))
        self.assertGreater(len(splits), 0)
        for tr_idx, te_idx in splits:
            self.assertLess(tr_idx.max() + 5, te_idx.min() + 1)
            self.assertEqual(len(set(tr_idx).intersection(set(te_idx))), 0)

    def test_label_direction_and_prob_sum(self):
        s = pd.Series([100, 100, 100, 100, 100, 105, 100, 95])
        y = label_direction(s, horizon=5, up_threshold_pct=1.0, down_threshold_pct=-1.0)
        self.assertEqual(y.iloc[0], 2.0)  # +5% => UP
        self.assertEqual(y.iloc[1], 1.0)  # 0% => FLAT
        self.assertEqual(y.iloc[2], 0.0)  # -5% => DOWN

        p0, p1, p2 = normalize_probs(np.array([0.23, 0.44, 0.33]))
        self.assertAlmostEqual(p0 + p1 + p2, 1.0, places=5)

    def test_ml_pipeline_walk_forward_runs(self):
        daily = _make_sample_daily(260)
        mkt = _make_sample_daily(260, seed=9)[["trade_date", "close"]]
        feat_df = compute_indicators(daily, mkt)
        res = evaluate_walk_forward(feat_df, DAILY_FEATURES, horizon=5, train_window=100, test_window=25)
        self.assertIn("logistic_regression", res)
        self.assertEqual(res["logistic_regression"]["status"], "OK")
        self.assertIn("random_forest", res)
        self.assertEqual(res["random_forest"]["status"], "OK")

    def test_llm_report_schema_validation(self):
        valid = json.dumps({
            "stock_summary": "샘플 종목 요약",
            "recent_price_flow": "최근 5일 소폭 상승",
            "technical_indicators_analysis": "RSI 55 수준",
            "relative_performance": "시장 대비 +0.8%",
            "prediction_probabilities_note": "상승 확률 45%",
            "positive_factors": ["단기 이동평균 상향"],
            "risk_factors": ["변동성 확대 가능성"],
            "interpretation": "확인 가능한 범위 내 중립적 해석",
            "data_as_of": "2026-12-21T00:00:00Z",
            "limitations": "외부 뉴스 미반영",
            "evidence_status": "SUFFICIENT",
        })
        parsed = validate_report_json(valid)
        self.assertEqual(parsed.evidence_status, "SUFFICIENT")

        with self.assertRaises(Exception):
            validate_report_json(json.dumps({"stock_summary": "불완전 JSON"}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
