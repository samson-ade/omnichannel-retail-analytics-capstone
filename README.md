# Omnichannel Retail Customer Analytics & Campaign Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/API%20%26%20Swagger-FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%201.8.0-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Visuals-Plotly-3F4F75?logo=plotly&logoColor=white)
![Render](https://img.shields.io/badge/Deploy-Render%20Blueprint-46E3B7?logo=render&logoColor=black)

An end-to-end **Capstone Project (Module 11)** decision-support system and production ML platform synthesizing UK 2023 retail transaction records, January 2024 marketing campaign responses, and unstructured customer review text into two live cloud services deployed via a single **Render Blueprint (`render.yaml`)**:

1. **Interactive Visual Dashboard (Streamlit):** An 8-tab executive and analytical platform covering Phases 1–6.
2. **Campaign Response Prediction API + Swagger UI (FastAPI):** A production REST API serving the preserved Phase 4 champion Random Forest classifier (`Test AUC 0.7653`) with interactive OpenAPI/Swagger documentation (`/docs`), ReDoc (`/redoc`), batch scoring (`/predict-batch`), and a standalone browser simulator (`/interactive-tester`).

**Author:** Oluwaseyi Adefule • **Program:** Postgraduate Diploma in Computer Science (Artificial Intelligence & Machine Learning)

---

## Executive KPI Snapshot

| Metric | Verified Value | Context |
| --- | --- | --- |
| **Targeted Customer Cohort** | **3,834 profiles** | 100% cleansed customer master table (`15` engineered variables) |
| **Annual Cleansed Sales** | **€6,264,996** | Computed across **332,664** validated UK/IRE transaction lines (Peak: November at €950,586) |
| **Baseline Campaign Response Rate** | **40.56%** | **1,555** responders vs. **2,279** non-responders |
| **Champion Model Discrimination** | **0.7653 Test AUC** | Tuned Random Forest (`200` trees) — **+17.8% relative AUC lift** over Logistic Regression (`0.6499`) |
| **Customer Reviews Analysed (NLP)** | **965 reviews** | **49.64% Negative** (479), **38.03% Positive** (367), **12.33% Neutral** (119) |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Artifacts["Preserved Analytical Artifacts (Phases 1–5)"]
        P1["Phase 1 Summaries\n(.pkl)"]
        P34["Phase 3 & 4 Splits\n& Benchmarks (.joblib / .pkl)"]
        P5["Phase 5 NLP Outputs\n(.csv)"]
        RF["Champion Model\nmodels/phase4_rf_model.pkl"]
    end

    subgraph Render["Render Blueprint Deployment (render.yaml)"]
        ST["Web Service 1: Streamlit Dashboard\ncapstone-retail-dashboard\n(8 Interactive Tabs)"]
        API["Web Service 2: FastAPI + Swagger\ncapstone-campaign-response-api\n(/docs, /predict, /predict-batch, /interactive-tester)"]
    end

    P1 --> ST
    P34 --> ST
    P5 --> ST
    RF --> ST
    RF --> API
```

---

## End-to-End Analytical Pipeline (Phases 1–6)

### Phase 1 — Data Management, Hygiene Audit & Temporal Seasonality
* Audited and cleansed raw UK retail transaction records down to **332,664 valid transaction lines** totaling **€6,264,995.68** in annual net sales.
* Engineered **15 customer-level behavioral and CRM features** merged with campaign outcomes for **3,834 customers**.
* Mapped monthly, day-of-week, shopping-period, and hourly trading rhythms, identifying peak commercial demand in **September–November** (peaking in **November at €950,585.74**).

### Phase 2 — Exploratory Data Analysis & Bivariate Associations
* Profiled behavioral differences between campaign responders and non-responders across spend, basket breadth (`Unique_Products`), purchase frequency (`Number_Invoices`), Net Promoter Score (`nps`), complaint history (`n_comp`), marketing touchpoints (`n_communications`), and `loyalty` status.
* Validated statistically significant relationships using non-parametric Mann–Whitney U and Chi-Square independence tests.

### Phase 3 — Econometric Modeling & Suppressor Paradox
* Estimated standardized Binary Logistic Regression models (`Test AUC = 0.6499`) to quantify marginal odds ratios and interpret directional attribution.
* Diagnosed multicollinearity and suppressor dynamics between behavioral volume variables, service complaints, and advocacy scores.

### Phase 4 — Machine Learning Tournament & Feature Importance
Five candidate classifiers were benchmarked on preserved train/test splits. The **Random Forest Classifier (`200` trees)** achieved the highest out-of-sample discrimination and balanced accuracy, and was preserved as `models/phase4_rf_model.pkl` (never refitted in production):

| Model | Train AUC | Test AUC | Test Accuracy | Test Sensitivity | Test Specificity | Test Balanced Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (Champion)** | **0.9996** | **0.7653** | **70.80%** | **52.41%** | 83.33% | **67.87%** |
| XGBoost | 0.8502 | 0.7471 | 70.01% | 40.19% | 90.35% | 65.27% |
| SVM | 0.7328 | 0.6880 | 65.06% | 49.84% | 75.44% | 62.64% |
| Naive Bayes | 0.6714 | 0.6536 | 64.67% | 24.76% | 91.89% | 58.32% |
| Logistic Regression (Benchmark) | 0.6704 | 0.6499 | 63.89% | 36.98% | 82.24% | 59.61% |

#### Champion Random Forest Feature Importances (7 Operational Predictors)

| Rank | Feature | Importance | Operational Meaning |
| ---: | --- | ---: | --- |
| 1 | `nps` | **24.57%** | Customer Net Promoter Score (0–10 advocacy rating) |
| 2 | `Customer_Sales` | **20.62%** | Net annual customer expenditure (€) |
| 3 | `Unique_Products` | **18.57%** | Count of distinct SKUs purchased |
| 4 | `n_communications` | **12.88%** | Volume of prior marketing touchpoints |
| 5 | `n_comp` | **10.05%** | Logged customer service complaints |
| 6 | `Number_Invoices` | **9.51%** | Discrete purchase frequency |
| 7 | `loyalty` | **3.80%** | Loyalty program enrollment flag (`1` = Enrolled, `0` = Non-Member) |

### Phase 5 — Voice of the Customer (NLP Sentiment & Friction Themes)
* Classified **965 customer reviews** using a multilingual DistilBERT sentiment model and extracted high-frequency positive vs. negative terms:
  * **Negative:** `479` reviews (**49.64%**) — dominated by operational friction (`checkout`, `delivery`, `app`, `experience`).
  * **Positive:** `367` reviews (**38.03%**) — driven by responsive `support`, `customer` service, and smooth `app` experience.
  * **Neutral:** `119` reviews (**12.33%**).
* Connects qualitative service friction directly to the quantitative drop in campaign response among customers with unresolved complaints.

### Phase 6 — Operational Campaign Targeting Engine & Deployment
Translates model probability $P(\text{Response}=1 \mid X)$ into three actionable CRM targeting tiers:

| Targeting Tier | Probability Band | Operational Marketing Action |
| --- | --- | --- |
| **High Priority** | `>= 60%` | Priority direct outreach & personalized offer |
| **Medium Opportunity** | `40% – 59%` | Targeted digital campaign & A/B incentive test |
| **Low Priority** | `< 40%` | Suppress high-cost outreach / low-cost nurture only |

---

## Interactive Visual Dashboard (`app.py`)

The Streamlit application (`app.py` + `tabs/`) organizes the entire Capstone into **8 interactive tabs**:

1. **Project Overview & High-Value Insights** (`tab_executive_summary.py`) — Executive narrative, strategic findings, and capital allocation frontier.
2. **Conceptual Framework & Variable Flow** (`tab0_conceptual_framework.py`) — Sankey flow mapping behavioral segments to campaign outcomes.
3. **Phase 1: Data Management & Temporal Series** (`tab1_phase1.py`) — Hygiene audit and monthly, daily, period, and hourly sales visuals.
4. **Phase 2: Exploratory Data Analysis & Associations** (`tab2_phase2.py`) — Interactive distributions, segmentation splits, and statistical tests.
5. **Phase 3: Econometric Modeling & Suppressor Paradox** (`tab3_phase3.py`) — Standardized logit coefficients, odds ratios, and suppressor comparison.
6. **Phase 4: Machine Learning Tournament & Benchmark** (`tab4_phase4.py`) — 5-model leaderboard, ROC/metric comparison, and Random Forest feature importances.
7. **Phase 5: Voice of the Customer & Feedback NLP** (`tab5_phase5.py`) — Sentiment breakdown, positive/negative term frequencies, and review exploration.
8. **Phase 6: Operational Scoring Engine & Simulator** (`tab6_phase6.py`) — Live single-customer simulator, preset personas, held-out batch scoring, and CSV lead export.

---

## Prediction REST API & Swagger UI (`fastapi_api/main.py`)

### Available Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | API overview, model summary, and endpoint directory |
| `GET` | `/docs` | Interactive **Swagger UI** for live API testing |
| `GET` | `/redoc` | ReDoc OpenAPI reference documentation |
| `GET` | `/interactive-tester` | Browser-based single-customer campaign simulator with preset personas |
| `GET` | `/health` | Readiness health check and loaded model verification |
| `GET` | `/model-info` | Benchmark metrics, required features, and targeting tier rules |
| `POST` | `/predict` | Score a single customer profile |
| `POST` | `/predict-batch` | Score a batch of customers and return aggregate tier counts |

### Example Request (`POST /predict`)

```bash
curl -X POST "https://capstone-campaign-response-api.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Customer_Sales": 1500.0,
    "Unique_Products": 45,
    "Number_Invoices": 4,
    "nps": 8.0,
    "n_comp": 0,
    "n_communications": 6,
    "loyalty": 1
  }'
```

### Example Response

```json
{
  "response_probability": 0.4668,
  "response_probability_pct": "46.68%",
  "predicted_response": 0,
  "predicted_response_label": "No Response Expected (Class 0)",
  "targeting_tier": "Medium Opportunity (40-59%)",
  "recommended_action": "Include in Targeted Digital Campaign & A/B Incentive Test",
  "input_features": {
    "Customer_Sales": 1500.0,
    "Unique_Products": 45,
    "Number_Invoices": 4,
    "nps": 8.0,
    "n_comp": 0,
    "n_communications": 6,
    "loyalty": 1
  }
}
```

---

## Phase 1–6 Jupyter Notebooks & Final Reports

### Jupyter Notebooks (`notebooks/`)
* [Phase 1 - Data Management.ipynb](notebooks/Phase%201%20-%20Data%20Management.ipynb) — Data hygiene audit, temporal feature engineering, and retail seasonality
* [Phase 2 - Data Analysis.ipynb](notebooks/Phase%202%20-%20Data%20Analysis.ipynb) — Exploratory data analysis, bivariate associations, and customer segmentation
* [Phase 3 - Binary Logistic Regression.ipynb](notebooks/Phase%203%20-%20Binary%20Logistic%20Regression.ipynb) — Econometric logit inference and suppressor paradox analysis
* [Phase 4 - ML Methods.ipynb](notebooks/Phase%204%20-%20ML%20Methods.ipynb) — Machine learning model tournament, hyperparameter tuning, and Random Forest champion export
* [Phase 5 - Sentiment Analysis.ipynb](notebooks/Phase%205%20-%20Sentiment%20Analysis.ipynb) — Voice of the Customer NLP sentiment analysis and theme extraction
* [Phase 6 - Deployment and Application Development.ipynb](notebooks/Phase%206%20-%20Deployment%20and%20Application%20Development.ipynb) — Operational scoring engine and application deployment architecture

### Final Reports (`reports/`)
* [Omnichannel Retail Customer Analytics & Campaign Intelligence Platform (Integrated Final).docx](reports/Omnichannel%20Retail%20Customer%20Analytics%20%26%20Campaign%20Intelligence%20Platform%20(Integrated%20Final).docx) — Integrated final Capstone thesis and business report
* [Capstone_Project_Universal_Dashboard_Technical_and_Business_Report.docx](reports/Capstone_Project_Universal_Dashboard_Technical_and_Business_Report.docx) — Technical architecture and dashboard documentation

---

## Repository Structure

```text
.
├── app.py                              # Streamlit visual dashboard entry point (8 tabs)
├── tabs/                               # Modular dashboard tab renderers & custom CSS
│   ├── __init__.py
│   ├── styles.py
│   ├── tab_executive_summary.py
│   ├── tab0_conceptual_framework.py
│   ├── tab1_phase1.py
│   ├── tab2_phase2.py
│   ├── tab3_phase3.py
│   ├── tab4_phase4.py
│   ├── tab5_phase5.py
│   └── tab6_phase6.py
├── fastapi_api/
│   ├── main.py                         # FastAPI + Swagger UI + /interactive-tester service
│   └── requirements.txt                # Lightweight API-only dependencies
├── models/
│   └── phase4_rf_model.pkl             # Preserved Phase 4 Random Forest champion (shared by both services)
├── Phase 1/import_export_dataframes/   # Cleansed summary & master campaign artifacts (.pkl)
├── Phase 3/                            # Econometric splits & AUC metrics (.joblib)
├── Phase 4/                            # Model tournament leaderboard & splits (.pkl / .joblib)
├── Phase 5/                            # Sentiment distribution & review term summaries (.csv)
├── notebooks/                          # Phase 1–6 Jupyter notebooks (.ipynb)
├── reports/                            # Final Capstone & technical reports (.docx)
├── .streamlit/config.toml              # Headless & reverse-proxy configuration for Render
├── render.yaml                         # Unified Render Blueprint deploying both web services
├── requirements.txt                    # Pinned Streamlit dashboard dependencies
└── README.md
```

---

## Running Locally

### Prerequisites
* Python `3.11+` (tested on `3.12.2` / Render `3.12.8`)

### 1. Clone the Repository
```bash
git clone https://github.com/samson-ade/omnichannel-retail-analytics-capstone.git
cd omnichannel-retail-analytics-capstone
```

### 2. Run the Streamlit Visual Dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open `http://localhost:8501`.

### 3. Run the FastAPI + Swagger UI Service
```bash
pip install -r fastapi_api/requirements.txt
uvicorn main:app --app-dir fastapi_api --reload --port 8000
```
* **Swagger UI:** `http://127.0.0.1:8000/docs`
* **ReDoc:** `http://127.0.0.1:8000/redoc`
* **Browser Simulator:** `http://127.0.0.1:8000/interactive-tester`
* **Health Check:** `http://127.0.0.1:8000/health`

---

## Deploying to Render (Unified Blueprint)

This repository includes a root [`render.yaml`](render.yaml) Blueprint that provisions both web services automatically:

1. Push the repository to GitHub (`main` branch).
2. Open [Render Dashboard](https://dashboard.render.com/) and click **New +** → **Blueprint**.
3. Connect `samson-ade/omnichannel-retail-analytics-capstone`. Render detects `render.yaml` and configures:
   * **`capstone-retail-dashboard`** (`streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`)
   * **`capstone-campaign-response-api`** (`uvicorn main:app --app-dir fastapi_api --host 0.0.0.0 --port $PORT`, health check `/health`)
4. Click **Apply** and wait for both builds to complete.

### Live Render Endpoints (after Blueprint deploy)

| Service | Live URL | Purpose |
| --- | --- | --- |
| **Visual Dashboard** | `https://capstone-retail-dashboard.onrender.com` | Full 8-tab Streamlit analytics platform |
| **Swagger UI** | `https://capstone-campaign-response-api.onrender.com/docs` | Interactive REST API testing & OpenAPI docs |
| **Browser Simulator** | `https://capstone-campaign-response-api.onrender.com/interactive-tester` | Lightweight HTML customer response simulator |
| **Health Check** | `https://capstone-campaign-response-api.onrender.com/health` | Service and model readiness check |

### Cloud Free-Tier Engineering Notes
* **Single Shared Model Artifact:** Both services load `models/phase4_rf_model.pkl` without duplicating the 16 MB binary across folders.
* **512 MB RAM Optimization:** Raw transaction-level pickles (`phase1_data_RS_clean.pkl`, `phase1_date_time.pkl`) and heavy PyTorch/DistilBERT runtime weights are intentionally omitted from cloud deployment. All Phase 1–5 charts and KPIs render accurately from pre-aggregated artifacts, while the optional live DistilBERT review box in Tab 5 degrades gracefully to offline mode.
* **Cold Starts:** On Render's Free plan, services spin down after 15 minutes of inactivity and take ~30–60 seconds to wake on the first request.
* **Dependency Pinning:** `scikit-learn==1.8.0`, `pandas>=2.2.0,<3.0.0`, and `numpy>=2.0.0,<3.0.0` are pinned to match the preserved model and serialized DataFrame artifacts cleanly.
