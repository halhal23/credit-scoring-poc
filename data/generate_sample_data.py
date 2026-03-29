"""サンプル与信データ生成スクリプト"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_sample_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 特徴量生成
    annual_income = np.clip(rng.normal(500, 200, n_samples), 200, 1200).astype(int)
    years_employed = rng.integers(0, 31, n_samples)
    debt_ratio = np.clip(rng.normal(40, 20, n_samples), 0, 100).round(1)
    payment_delays = rng.poisson(1.5, n_samples).clip(0, 10)
    age = rng.integers(22, 66, n_samples)
    gender = rng.binomial(1, 0.45, n_samples)  # 45%が女性

    # デフォルトラベル生成（特徴量と相関を持たせる）
    logit = (
        -1.2
        + (-0.003 * annual_income)
        + (-0.05 * years_employed)
        + (0.03 * debt_ratio)
        + (0.4 * payment_delays)
        + (-0.01 * age)
        + rng.normal(0, 0.5, n_samples)
    )
    prob_default = 1 / (1 + np.exp(-logit))
    is_default = (rng.random(n_samples) < prob_default).astype(int)

    df = pd.DataFrame({
        "annual_income": annual_income,
        "years_employed": years_employed,
        "debt_ratio": debt_ratio,
        "payment_delays": payment_delays,
        "age": age,
        "gender": gender,
        "is_default": is_default,
    })

    return df


def main():
    output_path = Path(__file__).parent / "sample_credit_data.parquet"

    df = generate_sample_data()
    df.to_parquet(output_path, index=False)

    print(f"データ生成完了: {len(df)} 件 → {output_path}")
    print(f"デフォルト率: {df['is_default'].mean():.1%}")
    print("\n基本統計量:")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
