"""SHAP説明生成モジュール"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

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

FEATURE_LABELS = {
    "annual_income": "年収",
    "years_employed": "勤続年数",
    "debt_ratio": "借入比率",
    "payment_delays": "遅延回数",
    "age": "年齢",
    "debt_income_ratio": "収入対借入指標",
    "stability_score": "安定性スコア",
}

# 改善提案テンプレート
IMPROVEMENT_TEMPLATES = {
    "annual_income": "年収を現在の{current}万円からさらに上げることで承認確率が上がります",
    "years_employed": "勤続年数を重ねることで承認確率が改善します（現在{current}年）",
    "debt_ratio": "借入比率を現在の{current}%から{target}%以下にすると承認確率が上がります",
    "payment_delays": "遅延回数を減らすことが重要です（現在{current}回）。返済を滞りなく行いましょう",
    "age": None,
    "debt_income_ratio": "借入比率を下げるか年収を上げて収入対借入指標を改善しましょう",
    "stability_score": "現在の職場での勤続を続けることで安定性スコアが改善します",
}


class ShapExplainer:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        # CalibratedClassifierCVの中のRandomForestを取得
        base_rf = self.model.calibrated_classifiers_[0].estimator
        self.explainer = shap.TreeExplainer(base_rf)

    def get_shap_explanation(self, features: dict) -> dict:
        # 特徴量エンジニアリング
        features = dict(features)
        features["debt_income_ratio"] = features["debt_ratio"] / (
            features["annual_income"] / 100
        )
        features["stability_score"] = features["years_employed"] / (
            features["age"] - 22 + 1
        )

        X = pd.DataFrame([{col: features[col] for col in FEATURE_COLS}])
        shap_values = self.explainer.shap_values(X)

        # デフォルトクラス(1)のSHAP値を使用
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        elif shap_values.ndim == 3:
            # shape: (n_samples, n_features, n_classes)
            sv = shap_values[0, :, 1]
        else:
            sv = shap_values[0]

        # 各特徴量のSHAP値
        feature_shap = {}
        for col, val in zip(FEATURE_COLS, sv):
            feature_shap[col] = {
                "label": FEATURE_LABELS[col],
                "shap_value": round(float(val), 4),
                "direction": "否決方向" if val > 0 else "承認方向",
                "input_value": round(features[col], 4),
            }

        # 否決方向の上位3特徴量
        reject_factors = sorted(
            [(col, v) for col, v in zip(FEATURE_COLS, sv) if v > 0],
            key=lambda x: x[1],
            reverse=True,
        )[:3]

        top_reject = []
        for col, shap_val in reject_factors:
            top_reject.append({
                "feature": col,
                "label": FEATURE_LABELS[col],
                "shap_value": round(float(shap_val), 4),
                "input_value": round(features[col], 4),
            })

        # 改善提案
        suggestions = []
        for col, _ in reject_factors:
            template = IMPROVEMENT_TEMPLATES.get(col)
            if template is None:
                continue
            current = features[col]
            if col == "debt_ratio":
                target = max(10, current * 0.7)
                msg = template.format(current=round(current, 1), target=round(target, 0))
            else:
                msg = template.format(current=round(current, 1))
            suggestions.append(msg)

        return {
            "feature_shap": feature_shap,
            "top_reject_factors": top_reject,
            "improvement_suggestions": suggestions,
        }


def main():
    explainer = ShapExplainer()
    result = explainer.get_shap_explanation({
        "annual_income": 300,
        "years_employed": 2,
        "debt_ratio": 62,
        "payment_delays": 3,
        "age": 28,
        "gender": 0,
    })

    print("=== SHAP説明 ===")
    for col, info in result["feature_shap"].items():
        print(f"  {info['label']}: {info['shap_value']:+.4f} ({info['direction']})")

    print("\n=== 否決理由 TOP 3 ===")
    for f in result["top_reject_factors"]:
        print(f"  {f['label']}（入力: {f['input_value']}）→ SHAP: {f['shap_value']:+.4f}")

    print("\n=== 改善提案 ===")
    for s in result["improvement_suggestions"]:
        print(f"  - {s}")


if __name__ == "__main__":
    main()
