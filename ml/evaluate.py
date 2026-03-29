"""評価・公平性チェックモジュール"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
)
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_credit_data.parquet"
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


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["debt_income_ratio"] = df["debt_ratio"] / (df["annual_income"] / 100)
    df["stability_score"] = df["years_employed"] / (df["age"] - 22 + 1)
    return df


def approval_rate(y_true, y_pred):
    """承認率（予測が0=正常の割合）"""
    return (y_pred == 0).mean()


def false_negative_rate(y_true, y_pred):
    """False Negative Rate（本来承認すべき人を否決した率）
    ここでは「正常(0)なのにデフォルト(1)と予測された率」"""
    mask = y_true == 0
    if mask.sum() == 0:
        return 0.0
    return (y_pred[mask] == 1).mean()


def evaluate():
    df = pd.read_parquet(DATA_PATH)
    df = add_features(df)

    model = joblib.load(MODEL_PATH)

    X = df[FEATURE_COLS]
    y = df["is_default"]
    gender = df["gender"].map({0: "男性", 1: "女性"})

    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # 基本指標
    auc = roc_auc_score(y, y_prob)
    pos_probs = y_prob[y == 1]
    neg_probs = y_prob[y == 0]
    ks = ks_2samp(pos_probs, neg_probs).statistic
    gini = 2 * auc - 1

    print("=" * 50)
    print("         モデル評価指標")
    print("=" * 50)
    print(f"  AUC-ROC:    {auc:.4f}")
    print(f"  KS統計量:   {ks:.4f}")
    print(f"  Gini係数:   {gini:.4f}")

    # 公平性評価
    print("\n" + "=" * 50)
    print("         公平性評価（性別）")
    print("=" * 50)

    mf = MetricFrame(
        metrics={
            "承認率": approval_rate,
            "False Negative Rate": false_negative_rate,
        },
        y_true=y,
        y_pred=y_pred,
        sensitive_features=gender,
    )

    print("\nグループ別指標:")
    print(mf.by_group.to_string())
    print(f"\n全体:")
    print(mf.overall.to_string())

    # Demographic Parity / Equalized Odds
    dp_diff = demographic_parity_difference(
        y, y_pred, sensitive_features=gender
    )
    eo_diff = equalized_odds_difference(
        y, y_pred, sensitive_features=gender
    )

    print(f"\nDemographic Parity Difference: {dp_diff:.4f}")
    print(f"Equalized Odds Difference:     {eo_diff:.4f}")

    if abs(dp_diff) > 0.05:
        print(f"\n⚠ 警告: Demographic Parity Difference ({dp_diff:.4f}) が閾値0.05を超えています。")
        print("  → モデルの公平性に問題がある可能性があります。")
    else:
        print(f"\n✓ Demographic Parity Difference は閾値0.05以内です。")

    return {
        "auc_roc": round(auc, 4),
        "ks_statistic": round(ks, 4),
        "gini": round(gini, 4),
        "demographic_parity_diff": round(dp_diff, 4),
        "equalized_odds_diff": round(eo_diff, 4),
        "fairness_by_group": mf.by_group.to_dict(),
    }


if __name__ == "__main__":
    evaluate()
