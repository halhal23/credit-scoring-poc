"""推論ロジック"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "rf_model.joblib"
FEATURE_COLS = [
    "annual_income",
    "years_employed",
    "debt_ratio",
    "payment_delays",
    "age",
    "debt_income_ratio",
    "stability_score",
]


def add_features(raw: dict) -> dict:
    features = dict(raw)
    features["debt_income_ratio"] = features["debt_ratio"] / (
        features["annual_income"] / 100
    )
    features["stability_score"] = features["years_employed"] / (
        features["age"] - 22 + 1
    )
    return features


def predict(features: dict) -> dict:
    """推論: デフォルト確率とクレジットスコアを返す"""
    model = joblib.load(MODEL_PATH)
    enriched = add_features(features)
    X = pd.DataFrame([{col: enriched[col] for col in FEATURE_COLS}])
    prob = float(model.predict_proba(X)[:, 1][0])

    # クレジットスコア: 確率を0-1000にマッピング（低いほどリスク高）
    credit_score = int(round(1000 * (1 - prob)))

    # 判定ロジック
    if prob < 0.3:
        decision = "approve"
        reason = "デフォルト確率が低く、承認基準を満たしています"
    elif prob < 0.5:
        decision = "review"
        reason = "デフォルト確率が中程度のため、追加審査が必要です"
    else:
        decision = "reject"
        reason = "デフォルト確率が高く、現時点では否決となります"

    return {
        "default_probability": round(prob, 4),
        "credit_score": credit_score,
        "decision": decision,
        "decision_reason": reason,
    }
