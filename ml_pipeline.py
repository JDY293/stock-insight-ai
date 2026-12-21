import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    HAS_XGBOOST = False


DAILY_FEATURES = [
    "sma_5", "sma_20", "sma_60",
    "ema_12", "ema_26",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_mid", "bb_upper", "bb_lower",
    "vol_ma_20", "vol_change_pct",
    "ret_5d_pct", "ret_20d_pct", "rel_ret_5d_pct",
]

HOURLY_EXTRA_FEATURES = ["h_price_chg", "h_vol_chg"]


def label_direction(
    close_series: pd.Series,
    horizon: int = 5,
    up_threshold_pct: float = 1.0,
    down_threshold_pct: float = -1.0,
) -> pd.Series:
    """
    R5 = (close[t+horizon] - close[t]) / close[t] * 100
    0 = DOWN, 1 = FLAT, 2 = UP
    """
    r_h = (close_series.shift(-horizon) - close_series) / close_series * 100.0
    y = pd.Series(np.nan, index=close_series.index, dtype="float")
    y[r_h < down_threshold_pct] = 0.0
    y[(r_h >= down_threshold_pct) & (r_h <= up_threshold_pct)] = 1.0
    y[r_h > up_threshold_pct] = 2.0
    return y


def walk_forward_splits(n_samples: int, train_window: int, test_window: int, embargo: int = 5):
    """
    Strictly chronological Walk-forward splits with embargo to prevent
    overlapping target leakage between train and test windows.
    """
    if train_window <= 0 or test_window <= 0 or embargo < 0:
        raise ValueError("Invalid walk-forward window parameters.")
    start = train_window
    while start + embargo + test_window <= n_samples:
        train_idx = np.arange(0, start)
        test_start = start + embargo
        test_idx = np.arange(test_start, test_start + test_window)
        yield train_idx, test_idx
        start += test_window


def normalize_probs(probs: np.ndarray) -> tuple[float, float, float]:
    """Ensures (prob_down, prob_flat, prob_up) sum strictly to 1.0."""
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    total = float(p.sum())
    if total <= 0.0:
        return (0.0, 1.0, 0.0)
    p = p / total
    p0 = round(float(p[0]), 5)
    p1 = round(float(p[1]), 5)
    p2 = round(1.0 - p0 - p1, 5)
    return (p0, p1, p2)


def build_models() -> dict:
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=6, random_state=42, n_jobs=-1
        ),
    }
    if HAS_XGBOOST:
        models["xgboost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
        )
    return models


def _expand_proba(model, X: pd.DataFrame) -> np.ndarray:
    raw = model.predict_proba(X)
    full = np.zeros((len(X), 3), dtype=float)
    classes = list(model.classes_)
    for i, c in enumerate(classes):
        full[:, int(c)] = raw[:, i]
    return full


def evaluate_walk_forward(
    df: pd.DataFrame,
    feature_cols: list[str],
    horizon: int = 5,
    train_window: int = 120,
    test_window: int = 30,
) -> dict:
    work = df.copy()
    work["target"] = label_direction(work["close"].astype(float), horizon=horizon)
    work = work.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)

    X = work[feature_cols].astype(float)
    y = work["target"].astype(int).values

    results = {}
    for name, model in build_models().items():
        y_true_all, y_pred_all, probs_all = [], [], []
        for tr_idx, te_idx in walk_forward_splits(len(work), train_window, test_window, embargo=horizon):
            if len(np.unique(y[tr_idx])) < 2:
                continue
            model.fit(X.iloc[tr_idx], y[tr_idx])
            proba = _expand_proba(model, X.iloc[te_idx])
            pred = np.argmax(proba, axis=1)
            y_true_all.extend(y[te_idx].tolist())
            y_pred_all.extend(pred.tolist())
            probs_all.extend(proba.tolist())

        if not y_true_all:
            results[name] = {"status": "INSUFFICIENT_DATA"}
            continue

        probs_arr = np.asarray(probs_all, dtype=float)
        y_true_arr = np.asarray(y_true_all, dtype=int)
        y_pred_arr = np.asarray(y_pred_all, dtype=int)
        one_hot = np.eye(3)[y_true_arr]
        brier = float(np.mean(np.sum((probs_arr - one_hot) ** 2, axis=1)))

        results[name] = {
            "status": "OK",
            "n_samples": len(y_true_all),
            "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
            "f1_macro": round(float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
            "log_loss": round(float(log_loss(y_true_arr, np.clip(probs_arr, 1e-6, 1.0), labels=[0, 1, 2])), 4),
            "brier_score": round(brier, 4),
            "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1, 2]).tolist(),
        }

    return results
