"""学習パイプライン: RandomForest + Calibration + MLflow"""

import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_credit_data.parquet"
MODEL_DIR = PROJECT_ROOT / "models"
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
    """特徴量エンジニアリング"""
    df = df.copy()
    df["debt_income_ratio"] = df["debt_ratio"] / (df["annual_income"] / 100)
    df["stability_score"] = df["years_employed"] / (df["age"] - 22 + 1)
    return df


def compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """KS統計量"""
    pos_probs = y_prob[y_true == 1]
    neg_probs = y_prob[y_true == 0]
    return ks_2samp(pos_probs, neg_probs).statistic


def train():
    # データ読み込み
    df = pd.read_parquet(DATA_PATH)
    df = add_features(df)

    X = df[FEATURE_COLS]
    y = df["is_default"]

    # 分割 70/15/15
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # RandomForest学習
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # Platt Scaling
    calibrated = CalibratedClassifierCV(rf, method="sigmoid", cv=5)
    calibrated.fit(X_train, y_train)

    # テストセットで評価
    y_prob = calibrated.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_prob)
    ks = compute_ks(y_test.values, y_prob)
    gini = 2 * auc - 1
    oob = rf.oob_score_

    print(f"\n=== テストセット評価 ===")
    print(f"AUC-ROC:  {auc:.4f}")
    print(f"KS統計量: {ks:.4f}")
    print(f"Gini係数: {gini:.4f}")
    print(f"OOBスコア: {oob:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['正常', 'デフォルト'])}")

    # MLflow ログ
    mlflow.set_tracking_uri(str(PROJECT_ROOT / "mlruns"))
    mlflow.set_experiment("credit-scoring-rf")

    with mlflow.start_run(run_name="rf_v1"):
        mlflow.log_params({
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 20,
            "class_weight": "balanced",
            "calibration": "platt_scaling",
            "features": FEATURE_COLS,
        })
        mlflow.log_metrics({
            "auc_roc": auc,
            "ks_statistic": ks,
            "gini": gini,
            "oob_score": oob,
        })
        mlflow.sklearn.log_model(calibrated, "model")

    # モデル保存
    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "rf_model.joblib"
    joblib.dump(calibrated, model_path)
    print(f"\nモデル保存: {model_path}")

    # 特徴量重要度
    importances = dict(zip(FEATURE_COLS, rf.feature_importances_.tolist()))
    importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
    importance_path = MODEL_DIR / "feature_importance.json"
    with open(importance_path, "w") as f:
        json.dump(importances, f, indent=2, ensure_ascii=False)
    print(f"特徴量重要度保存: {importance_path}")
    for name, imp in importances.items():
        print(f"  {name}: {imp:.4f}")

    # メトリクス保存（APIで使用）
    metrics = {
        "auc_roc": round(auc, 4),
        "ks_statistic": round(ks, 4),
        "gini": round(gini, 4),
        "oob_score": round(oob, 4),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return calibrated, metrics


if __name__ == "__main__":
    train()
