# Credit Scoring PoC - 与信評価MLシステム

Random Forestによる与信評価モデルのPoC。データ生成から学習・推論・XAI・公平性評価まで一気通貫で動作するWebアプリケーション。

## 技術スタック

| カテゴリ | 技術 |
|---------|------|
| ML モデル | scikit-learn (RandomForest + CalibratedClassifierCV) |
| データ | pandas, pyarrow (Parquet) |
| XAI | SHAP (TreeExplainer) |
| 公平性 | Fairlearn (MetricFrame, Demographic Parity, Equalized Odds) |
| 実験管理 | MLflow |
| API | FastAPI + uvicorn + pydantic v2 |
| ログ | SQLite (推論ログ) |
| フロントエンド | Vanilla HTML/JS (単一ファイル) |

## セットアップ

```bash
# 1. 依存パッケージのインストール
pip install -r requirements.txt

# 2. サンプルデータ生成（1000件）
python data/generate_sample_data.py

# 3. モデル学習
python ml/train.py

# 4. 評価・公平性チェック（任意）
python ml/evaluate.py

# 5. SHAP説明のテスト（任意）
python ml/explain.py

# 6. APIサーバー起動
python api/main.py

# 7. ブラウザで開く
open frontend/index.html
```

サーバーは http://localhost:8000 で起動します。

## ディレクトリ構成

```
credit-scoring-poc/
├── data/
│   ├── generate_sample_data.py   # サンプルデータ生成（Parquet出力）
│   └── sample_credit_data.parquet
├── ml/
│   ├── train.py                  # 学習パイプライン（RF + Calibration + MLflow）
│   ├── predict.py                # 推論ロジック
│   ├── evaluate.py               # 評価指標 + Fairlearn公平性チェック
│   └── explain.py                # SHAP説明生成 + 改善提案
├── api/
│   └── main.py                   # FastAPI サーバー（4エンドポイント）
├── frontend/
│   └── index.html                # 審査UI（単一HTML）
├── models/                       # 学習済みモデル・メトリクス
├── mlruns/                       # MLflow実験ログ
├── requirements.txt
└── README.md
```

## 各スクリプトの役割と実行順序

| 順序 | スクリプト | 役割 |
|-----|-----------|------|
| 1 | `data/generate_sample_data.py` | 1000件のサンプル与信データをParquet形式で生成。デフォルト率約15%。 |
| 2 | `ml/train.py` | RandomForest学習 → Platt Scaling → MLflow記録 → モデル保存 |
| 3 | `ml/evaluate.py` | AUC/KS/Gini評価 + 性別グループ別のFairlearn公平性チェック |
| 4 | `ml/explain.py` | SHAP TreeExplainerによる個別説明・否決理由・改善提案生成 |
| 5 | `api/main.py` | FastAPIサーバー（推論API + モデル情報API） |

## APIエンドポイント

### `GET /health`
ヘルスチェック。モデルバージョンと学習日時を返す。

### `POST /predict`
与信審査の実行。申請者情報を受け取り、デフォルト確率・クレジットスコア・判定・SHAP説明を返す。

```json
// リクエスト
{
  "annual_income": 420,
  "years_employed": 4,
  "debt_ratio": 62,
  "payment_delays": 1,
  "age": 35,
  "gender": 0
}

// レスポンス
{
  "applicant_id": "uuid",
  "default_probability": 0.356,
  "credit_score": 644,
  "decision": "review",
  "decision_reason": "...",
  "shap_explanation": {
    "top_reject_factors": [...],
    "improvement_suggestions": [...]
  },
  "processing_time_ms": 45
}
```

### `GET /model/metrics`
学習時の評価指標（AUC-ROC, KS, Gini）と公平性指標を返す。

### `GET /model/feature_importance`
特徴量重要度（MDI）の一覧を返す。

## 本番環境との対応関係

| PoC | 本番（SageMaker / Databricks） |
|-----|------|
| `generate_sample_data.py` | 実データETLパイプライン（Glue / Databricks Jobs） |
| `train.py` (ローカル実行) | SageMaker Training Job / Databricks MLflow Experiment |
| `models/rf_model.joblib` | SageMaker Model Registry / MLflow Model Registry |
| `mlruns/` (ローカルFS) | MLflow Tracking Server (RDS + S3) |
| `api/main.py` (uvicorn) | SageMaker Endpoint / Databricks Model Serving |
| `predictions.db` (SQLite) | DynamoDB / Delta Table によるログ |
| `evaluate.py` (手動実行) | 定期バッチによるモデル監視・ドリフト検知 |
| `explain.py` (リクエスト時) | SageMaker Clarify / リアルタイム説明API |
