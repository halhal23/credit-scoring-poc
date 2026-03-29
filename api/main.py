"""FastAPI サーバー: 与信評価API"""

import json
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.explain import ShapExplainer
from ml.predict import predict as ml_predict

MODEL_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "api" / "predictions.db"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    get_explainer()
    yield


app = FastAPI(title="Credit Scoring API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# グローバル
explainer: ShapExplainer | None = None


def get_explainer() -> ShapExplainer:
    global explainer
    if explainer is None:
        explainer = ShapExplainer()
    return explainer


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            applicant_id TEXT PRIMARY KEY,
            request_json TEXT,
            response_json TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(applicant_id: str, request_data: dict, response_data: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO predictions (applicant_id, request_json, response_json, created_at) VALUES (?, ?, ?, ?)",
        (
            applicant_id,
            json.dumps(request_data, ensure_ascii=False),
            json.dumps(response_data, ensure_ascii=False, default=str),
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    conn.close()


# --- Schemas ---


class PredictRequest(BaseModel):
    annual_income: float = Field(..., ge=0, description="年収（万円）")
    years_employed: int = Field(..., ge=0, description="勤続年数")
    debt_ratio: float = Field(..., ge=0, le=100, description="借入比率（%）")
    payment_delays: int = Field(..., ge=0, description="遅延回数")
    age: int = Field(..., ge=22, description="年齢")
    gender: int = Field(..., ge=0, le=1, description="性別（0=男性, 1=女性）")


class RejectFactor(BaseModel):
    feature: str
    label: str
    shap_value: float
    input_value: float


class ShapExplanation(BaseModel):
    top_reject_factors: list[RejectFactor]
    improvement_suggestions: list[str]


class PredictResponse(BaseModel):
    applicant_id: str
    default_probability: float
    credit_score: int
    decision: str
    decision_reason: str
    shap_explanation: ShapExplanation
    processing_time_ms: int


class HealthResponse(BaseModel):
    status: str
    model_version: str
    trained_at: str


# --- Endpoints ---


@app.get("/health", response_model=HealthResponse)
def health():
    model_path = MODEL_DIR / "rf_model.joblib"
    trained_at = ""
    if model_path.exists():
        mtime = model_path.stat().st_mtime
        trained_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
    return HealthResponse(
        status="ok",
        model_version="rf_v1_calibrated",
        trained_at=trained_at,
    )


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    start = time.time()
    applicant_id = str(uuid.uuid4())

    features = req.model_dump()
    result = ml_predict(features)

    shap_result = get_explainer().get_shap_explanation(features)

    elapsed_ms = int((time.time() - start) * 1000)

    response = PredictResponse(
        applicant_id=applicant_id,
        default_probability=result["default_probability"],
        credit_score=result["credit_score"],
        decision=result["decision"],
        decision_reason=result["decision_reason"],
        shap_explanation=ShapExplanation(
            top_reject_factors=[
                RejectFactor(**f) for f in shap_result["top_reject_factors"]
            ],
            improvement_suggestions=shap_result["improvement_suggestions"],
        ),
        processing_time_ms=elapsed_ms,
    )

    log_prediction(applicant_id, features, response.model_dump())
    return response


@app.get("/model/metrics")
def model_metrics():
    metrics_path = MODEL_DIR / "metrics.json"
    if not metrics_path.exists():
        return {"error": "メトリクスが見つかりません。先にモデルを学習してください。"}
    with open(metrics_path) as f:
        metrics = json.load(f)

    # 公平性指標も追加
    try:
        from ml.evaluate import evaluate
        fairness = evaluate()
        metrics["demographic_parity_diff"] = fairness["demographic_parity_diff"]
        metrics["equalized_odds_diff"] = fairness["equalized_odds_diff"]
        metrics["fairness_by_group"] = fairness["fairness_by_group"]
    except Exception:
        pass

    return metrics


@app.get("/model/feature_importance")
def feature_importance():
    path = MODEL_DIR / "feature_importance.json"
    if not path.exists():
        return {"error": "特徴量重要度が見つかりません。"}
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
