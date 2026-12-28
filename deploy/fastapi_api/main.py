"""Omnichannel Retail Customer Campaign Response Prediction API (Capstone Project — Phase 6).

FastAPI + Swagger UI service deploying the preserved Phase 4 champion Random Forest model
(`phase4_rf_model.pkl`) for real-time single-customer and batch campaign response scoring.
"""

import os
import sys
import warnings
from pathlib import Path
from typing import List

# Prevent optional dependencies compiled against NumPy 1.x from failing on NumPy 2.x
sys.modules.setdefault("bottleneck", None)
sys.modules.setdefault("numexpr", None)
sys.modules.setdefault("xarray", None)

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sklearn.exceptions import InconsistentVersionWarning

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# ---------------------------------------------------------------------------
# Application Initialization & Setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Omnichannel Retail Campaign Response Prediction API",
    description=(
        "Capstone Project (Module 11 — Phase 6) REST API powered by the preserved Phase 4 "
        "champion Random Forest Classifier (Test AUC 0.7653) to predict customer campaign "
        "response probability, assign operational targeting tiers, and support single or batch scoring."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for browser dashboards, Excel Web queries, and external clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model Loading & Verification
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "phase4_rf_model.pkl",
    BASE_DIR.parent / "models" / "phase4_rf_model.pkl",
    BASE_DIR.parent.parent / "Phase 4" / "phase4_rf_model.pkl",
]

FEATURE_NAMES = [
    "Customer_Sales",
    "Unique_Products",
    "Number_Invoices",
    "nps",
    "n_comp",
    "n_communications",
    "loyalty",
]

model = None
loaded_model_path = None
for candidate in MODEL_CANDIDATES:
    if candidate.exists():
        model = joblib.load(candidate)
        loaded_model_path = str(candidate)
        break


# ---------------------------------------------------------------------------
# Data Schemas (Pydantic Models)
# ---------------------------------------------------------------------------
class CustomerCampaignFeatures(BaseModel):
    Customer_Sales: float = Field(
        ...,
        description="Net annual customer sales expenditure in EUR (may be negative for net refunds)",
        examples=[1500.0],
    )
    Unique_Products: int = Field(
        ...,
        ge=0,
        description="Count of unique products purchased across all shopping visits",
        examples=[45],
    )
    Number_Invoices: int = Field(
        ...,
        ge=0,
        description="Total number of discrete purchase invoices",
        examples=[4],
    )
    nps: float = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="Customer Net Promoter Score (0 to 10)",
        examples=[8.0],
    )
    n_comp: int = Field(
        ...,
        ge=0,
        description="Number of customer complaints logged",
        examples=[0],
    )
    n_communications: int = Field(
        ...,
        ge=0,
        description="Number of marketing communications sent to the customer",
        examples=[6],
    )
    loyalty: int = Field(
        ...,
        ge=0,
        le=1,
        description="Loyalty program membership flag (1 = Enrolled, 0 = Non-Member)",
        examples=[1],
    )


class CampaignPredictionResponse(BaseModel):
    response_probability: float = Field(
        ..., description="Model-estimated conditional probability P(Response=1 | X)"
    )
    response_probability_pct: str = Field(
        ..., description="Formatted response probability percentage"
    )
    predicted_response: int = Field(
        ..., description="Binary classification (1 = Likely Responder, 0 = Non-Responder)"
    )
    predicted_response_label: str = Field(
        ..., description="Human-readable response classification label"
    )
    targeting_tier: str = Field(
        ...,
        description="Operational targeting tier: High Priority (>=60%), Medium Opportunity (40-59%), or Low Priority (<40%)",
    )
    recommended_action: str = Field(
        ..., description="Operational marketing recommendation based on targeting tier"
    )
    input_features: dict = Field(..., description="Echo of validated input features")


class BatchCustomerCampaignFeatures(BaseModel):
    customers: List[CustomerCampaignFeatures]


# ---------------------------------------------------------------------------
# Helper Decision Function
# ---------------------------------------------------------------------------
def classify_targeting_tier(prob: float, pred_class: int) -> tuple[str, str, str]:
    """Assign operational targeting tier and recommended campaign action."""
    pred_label = (
        "Will Respond Likely (Class 1)"
        if pred_class == 1
        else "No Response Expected (Class 0)"
    )
    if prob >= 0.60:
        return (
            pred_label,
            "High Priority (>=60%)",
            "Priority Direct Outreach & Personalised Offer",
        )
    elif prob >= 0.40:
        return (
            pred_label,
            "Medium Opportunity (40-59%)",
            "Include in Targeted Digital Campaign & A/B Incentive Test",
        )
    else:
        return (
            pred_label,
            "Low Priority (<40%)",
            "Suppress High-Cost Outreach / Low-Cost Nurture Only",
        )


def ensure_model_loaded():
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Champion Random Forest model artifact (phase4_rf_model.pkl) is not loaded.",
        )


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/", summary="API Root & Overview")
def home():
    return {
        "title": "Omnichannel Retail Campaign Response Prediction API",
        "project": "Module 11 — Capstone Project (Phase 6 Deployment)",
        "version": "1.0.0",
        "status": "online" if model is not None else "model_missing",
        "model": f"Random Forest Classifier ({getattr(model, 'n_estimators', 200)} trees, Test AUC 0.7653)",
        "features_required": FEATURE_NAMES,
        "endpoints": {
            "/docs": "GET - Interactive Swagger UI documentation",
            "/redoc": "GET - ReDoc API reference documentation",
            "/interactive-tester": "GET - Browser GUI simulator for testing customer profiles",
            "/health": "GET - Service health check and loaded model status",
            "/model-info": "GET - Model metadata, features, and targeting tier rules",
            "/predict": "POST - Predict campaign response probability for a single customer",
            "/predict-batch": "POST - Batch campaign scoring for multiple customer profiles",
        },
    }


@app.get("/health", summary="Health Check")
def health_check():
    ensure_model_loaded()
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_type": type(model).__name__,
        "n_estimators": getattr(model, "n_estimators", None),
        "features_expected": FEATURE_NAMES,
    }


@app.get("/model-info", summary="Model Metadata & Targeting Tier Rules")
def model_info():
    ensure_model_loaded()
    return {
        "model_name": "Champion Random Forest Classifier (Preserved Phase 4 Artifact)",
        "model_type": type(model).__name__,
        "n_estimators": getattr(model, "n_estimators", None),
        "benchmark_metrics": {
            "champion_test_auc": 0.7653,
            "logistic_regression_benchmark_auc": 0.6499,
            "baseline_cohort_response_rate_pct": 40.56,
        },
        "features_required": FEATURE_NAMES,
        "targeting_tiers": {
            "High Priority (>=60%)": "Response probability >= 0.60",
            "Medium Opportunity (40-59%)": "0.40 <= Response probability < 0.60",
            "Low Priority (<40%)": "Response probability < 0.40",
        },
    }


@app.post(
    "/predict",
    response_model=CampaignPredictionResponse,
    summary="Predict Single Customer Campaign Response",
)
def predict_campaign_response(customer: CustomerCampaignFeatures):
    """Score a single customer profile using the preserved Phase 4 Random Forest model."""
    ensure_model_loaded()

    payload = customer.model_dump()
    input_df = pd.DataFrame([payload])[FEATURE_NAMES]

    try:
        classes = list(model.classes_)
        pos_idx = classes.index(1)
        proba = float(model.predict_proba(input_df)[0, pos_idx])
        pred_class = int(model.predict(input_df)[0])
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(exc)}",
        )

    prob_rounded = round(proba, 4)
    pred_label, tier, action = classify_targeting_tier(prob_rounded, pred_class)

    return CampaignPredictionResponse(
        response_probability=prob_rounded,
        response_probability_pct=f"{prob_rounded * 100:.2f}%",
        predicted_response=pred_class,
        predicted_response_label=pred_label,
        targeting_tier=tier,
        recommended_action=action,
        input_features=payload,
    )


@app.post("/predict-batch", summary="Batch Customer Campaign Scoring")
def predict_batch(batch: BatchCustomerCampaignFeatures):
    """Score a batch of customer profiles and return per-customer predictions plus tier counts."""
    ensure_model_loaded()

    if not batch.customers:
        return {
            "total_records": 0,
            "summary": {
                "high_priority_count": 0,
                "medium_opportunity_count": 0,
                "low_priority_count": 0,
                "avg_response_probability": 0.0,
            },
            "predictions": [],
        }

    input_records = [c.model_dump() for c in batch.customers]
    input_df = pd.DataFrame(input_records)[FEATURE_NAMES]

    try:
        classes = list(model.classes_)
        pos_idx = classes.index(1)
        probabilities = model.predict_proba(input_df)[:, pos_idx]
        pred_classes = model.predict(input_df)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference error: {str(exc)}",
        )

    results = []
    high_cnt = med_cnt = low_cnt = 0

    for idx, (prob, pred_c) in enumerate(zip(probabilities, pred_classes)):
        prob_r = round(float(prob), 4)
        pred_int = int(pred_c)
        pred_label, tier, action = classify_targeting_tier(prob_r, pred_int)

        if prob_r >= 0.60:
            high_cnt += 1
        elif prob_r >= 0.40:
            med_cnt += 1
        else:
            low_cnt += 1

        results.append(
            {
                "index": idx + 1,
                "response_probability": prob_r,
                "response_probability_pct": f"{prob_r * 100:.2f}%",
                "predicted_response": pred_int,
                "predicted_response_label": pred_label,
                "targeting_tier": tier,
                "recommended_action": action,
                "input_features": input_records[idx],
            }
        )

    return {
        "total_records": len(results),
        "summary": {
            "high_priority_count": high_cnt,
            "medium_opportunity_count": med_cnt,
            "low_priority_count": low_cnt,
            "avg_response_probability": round(float(np.mean(probabilities)), 4),
        },
        "predictions": results,
    }


@app.get(
    "/interactive-tester",
    response_class=HTMLResponse,
    summary="Interactive Browser Campaign Simulator",
)
def interactive_tester():
    """Browser-based customer campaign response simulator connected to POST /predict."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Omnichannel Retail Campaign Response Simulator</title>
    <style>
        :root {
            --primary: #1e3a8a;
            --primary-hover: #1d4ed8;
            --bg: #f8fafc;
            --card: #ffffff;
            --border: #e2e8f0;
            --text: #0f172a;
            --muted: #64748b;
            --success: #16a34a;
            --warning: #d97706;
            --danger: #dc2626;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: var(--bg);
            color: var(--text);
            padding: 32px 16px;
        }
        .container { max-width: 780px; margin: 0 auto; }
        .header {
            background: linear-gradient(135deg, #0f172a, #1e3a8a);
            color: #ffffff;
            padding: 28px 32px;
            border-radius: 14px;
            margin-bottom: 24px;
        }
        .header h1 { font-size: 1.45rem; margin-bottom: 6px; }
        .header p { font-size: 0.9rem; color: #cbd5e1; }
        .header-links { margin-top: 14px; display: flex; gap: 12px; flex-wrap: wrap; }
        .header-links a {
            color: #93c5fd;
            font-size: 0.85rem;
            text-decoration: none;
            border: 1px solid rgba(147, 197, 253, 0.35);
            padding: 5px 12px;
            border-radius: 6px;
        }
        .header-links a:hover { background: rgba(255, 255, 255, 0.1); }
        .card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 24px 28px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .presets {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            margin: 12px 0 20px;
        }
        .preset-btn {
            background: #eff6ff;
            color: var(--primary);
            border: 1px solid #bfdbfe;
            border-radius: 8px;
            padding: 7px 12px;
            font-size: 0.82rem;
            font-weight: 600;
            cursor: pointer;
        }
        .preset-btn:hover { background: #dbeafe; }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 16px;
        }
        label {
            display: block;
            font-size: 0.82rem;
            font-weight: 600;
            color: #334155;
            margin-bottom: 6px;
        }
        input, select {
            width: 100%;
            padding: 9px 12px;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            font-size: 0.95rem;
        }
        .submit-btn {
            margin-top: 22px;
            width: 100%;
            background: var(--primary);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            padding: 13px;
            font-size: 1rem;
            font-weight: 700;
            cursor: pointer;
        }
        .submit-btn:hover { background: var(--primary-hover); }
        .result {
            display: none;
            margin-top: 22px;
            padding: 20px 24px;
            border-radius: 12px;
            border: 1px solid var(--border);
            border-left: 6px solid var(--primary);
            background: #f8fafc;
        }
        .result-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }
        .prob { font-size: 2rem; font-weight: 800; }
        .badge {
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            color: #ffffff;
        }
        .badge-high { background: var(--success); }
        .badge-med { background: var(--warning); }
        .badge-low { background: var(--danger); }
        .meta { margin-top: 10px; font-size: 0.92rem; color: #334155; line-height: 1.5; }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>Omnichannel Retail Campaign Response Simulator</h1>
        <p>Capstone Project (Module 11) • Champion Random Forest Classifier (Test AUC 0.7653)</p>
        <div class="header-links">
            <a href="/docs">Open Swagger UI (/docs)</a>
            <a href="/redoc">ReDoc (/redoc)</a>
            <a href="/model-info">Model Info JSON</a>
        </div>
    </div>

    <div class="card">
        <div style="font-weight: 700; font-size: 1rem;">Customer Behavioral Profile</div>
        <div class="presets">
            <button type="button" class="preset-btn" onclick="applyPreset(4500, 95, 5, 10, 0, 8, 1)">VIP Brand Advocate</button>
            <button type="button" class="preset-btn" onclick="applyPreset(6000, 110, 7, 2, 4, 4, 1)">Frustrated High-Spender</button>
            <button type="button" class="preset-btn" onclick="applyPreset(550, 18, 4, 7, 1, 5, 1)">Frequent Bargain Hunter</button>
            <button type="button" class="preset-btn" onclick="applyPreset(120, 4, 1, 3, 2, 2, 0)">Silent Disengaged</button>
        </div>

        <form id="campaignForm">
            <div class="grid">
                <div>
                    <label for="Customer_Sales">Annual Customer Sales (€)</label>
                    <input type="number" step="0.01" id="Customer_Sales" value="1500.0" required>
                </div>
                <div>
                    <label for="Unique_Products">Unique Products Purchased</label>
                    <input type="number" min="0" step="1" id="Unique_Products" value="45" required>
                </div>
                <div>
                    <label for="Number_Invoices">Number of Invoices</label>
                    <input type="number" min="0" step="1" id="Number_Invoices" value="4" required>
                </div>
                <div>
                    <label for="nps">Net Promoter Score (0–10)</label>
                    <input type="number" min="0" max="10" step="1" id="nps" value="8" required>
                </div>
                <div>
                    <label for="n_comp">Number of Complaints</label>
                    <input type="number" min="0" step="1" id="n_comp" value="0" required>
                </div>
                <div>
                    <label for="n_communications">Marketing Communications</label>
                    <input type="number" min="0" step="1" id="n_communications" value="6" required>
                </div>
                <div>
                    <label for="loyalty">Loyalty Program Member</label>
                    <select id="loyalty">
                        <option value="1" selected>1 — Enrolled Member</option>
                        <option value="0">0 — Non-Member</option>
                    </select>
                </div>
            </div>

            <button type="submit" class="submit-btn">Predict Campaign Response (POST /predict)</button>
        </form>

        <div id="resultBox" class="result">
            <div class="result-top">
                <div>
                    <div style="font-size: 0.78rem; text-transform: uppercase; color: var(--muted); font-weight: 700;">
                        Estimated Response Probability
                    </div>
                    <div id="probDisplay" class="prob">--</div>
                </div>
                <span id="tierBadge" class="badge">--</span>
            </div>
            <div class="meta">
                <div><strong>Classification:</strong> <span id="labelDisplay">--</span></div>
                <div><strong>Recommended Action:</strong> <span id="actionDisplay">--</span></div>
            </div>
        </div>
    </div>
</div>

<script>
function applyPreset(sales, products, invoices, nps, comp, comm, loyalty) {
    document.getElementById('Customer_Sales').value = sales;
    document.getElementById('Unique_Products').value = products;
    document.getElementById('Number_Invoices').value = invoices;
    document.getElementById('nps').value = nps;
    document.getElementById('n_comp').value = comp;
    document.getElementById('n_communications').value = comm;
    document.getElementById('loyalty').value = String(loyalty);
}

document.getElementById('campaignForm').addEventListener('submit', async function (e) {
    e.preventDefault();
    const payload = {
        Customer_Sales: parseFloat(document.getElementById('Customer_Sales').value),
        Unique_Products: parseInt(document.getElementById('Unique_Products').value, 10),
        Number_Invoices: parseInt(document.getElementById('Number_Invoices').value, 10),
        nps: parseFloat(document.getElementById('nps').value),
        n_comp: parseInt(document.getElementById('n_comp').value, 10),
        n_communications: parseInt(document.getElementById('n_communications').value, 10),
        loyalty: parseInt(document.getElementById('loyalty').value, 10),
    };

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            alert('Validation/API Error: ' + JSON.stringify(data.detail || data));
            return;
        }

        const box = document.getElementById('resultBox');
        box.style.display = 'block';
        document.getElementById('probDisplay').innerText = data.response_probability_pct;
        document.getElementById('labelDisplay').innerText = data.predicted_response_label;
        document.getElementById('actionDisplay').innerText = data.recommended_action;

        const badge = document.getElementById('tierBadge');
        badge.innerText = data.targeting_tier;
        if (data.response_probability >= 0.60) {
            badge.className = 'badge badge-high';
            document.getElementById('probDisplay').style.color = 'var(--success)';
            box.style.borderLeftColor = 'var(--success)';
        } else if (data.response_probability >= 0.40) {
            badge.className = 'badge badge-med';
            document.getElementById('probDisplay').style.color = 'var(--warning)';
            box.style.borderLeftColor = 'var(--warning)';
        } else {
            badge.className = 'badge badge-low';
            document.getElementById('probDisplay').style.color = 'var(--danger)';
            box.style.borderLeftColor = 'var(--danger)';
        }
    } catch (err) {
        alert('Request failed: ' + err.message);
    }
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
