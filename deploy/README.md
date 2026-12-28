# Omnichannel Retail Customer Analytics & Campaign Intelligence Platform

End-to-end Capstone Project repository publishing **two Render web services** from a single repository via `render.yaml`, alongside the full **Phase 1–6 Jupyter Notebooks** and **Final Reports**:

1. **Interactive Visual Dashboard (Streamlit)** — 8-tab end-to-end analytics platform synthesizing Phases 1–6 (Data Hygiene, EDA, Econometric Logit, ML Tournament, Voice of Customer NLP, and Operational Campaign Lead Simulator).
2. **Campaign Response Prediction API + Swagger UI (FastAPI)** — REST API serving the preserved Phase 4 champion Random Forest Classifier (`models/phase4_rf_model.pkl`, Test AUC `0.7653`) with interactive Swagger UI (`/docs`), ReDoc (`/redoc`), and browser simulator (`/interactive-tester`).

## Project Notebooks & Final Reports

### Phase 1–6 Jupyter Notebooks (`notebooks/`)
* [Phase 1 - Data Management.ipynb](notebooks/Phase%201%20-%20Data%20Management.ipynb) — Data hygiene audit, temporal feature engineering, and retail seasonality
* [Phase 2 - Data Analysis.ipynb](notebooks/Phase%202%20-%20Data%20Analysis.ipynb) — Exploratory data analysis, bivariate associations, and customer segmentation
* [Phase 3 - Binary Logistic Regression.ipynb](notebooks/Phase%203%20-%20Binary%20Logistic%20Regression.ipynb) — Econometric logit inference and suppressor paradox analysis
* [Phase 4 - ML Methods.ipynb](notebooks/Phase%204%20-%20ML%20Methods.ipynb) — Machine learning model tournament, hyperparameter tuning, and Random Forest champion export
* [Phase 5 - Sentiment Analysis.ipynb](notebooks/Phase%205%20-%20Sentiment%20Analysis.ipynb) — Voice of the Customer NLP sentiment analysis and theme extraction
* [Phase 6 - Deployment and Application Development.ipynb](notebooks/Phase%206%20-%20Deployment%20and%20Application%20Development.ipynb) — Operational scoring engine and application deployment architecture

### Final Reports (`reports/`)
* [Omnichannel Retail Customer Analytics & Campaign Intelligence Platform (Integrated Final).docx](reports/Omnichannel%20Retail%20Customer%20Analytics%20%26%20Campaign%20Intelligence%20Platform%20(Integrated%20Final).docx)
* [Capstone_Project_Universal_Dashboard_Technical_and_Business_Report.docx](reports/Capstone_Project_Universal_Dashboard_Technical_and_Business_Report.docx)

## Live Render Endpoints (after Blueprint deploy)

| Service | Endpoint | Description |
| --- | --- | --- |
| **Visual Dashboard** | `https://capstone-retail-dashboard.onrender.com` | Full 8-tab Streamlit analytics dashboard |
| **FastAPI Root** | `https://capstone-campaign-response-api.onrender.com/` | API overview and endpoint index |
| **Swagger UI** | `https://capstone-campaign-response-api.onrender.com/docs` | Interactive OpenAPI / Swagger testing UI |
| **ReDoc** | `https://capstone-campaign-response-api.onrender.com/redoc` | ReDoc API reference |
| **Browser Simulator** | `https://capstone-campaign-response-api.onrender.com/interactive-tester` | Standalone HTML single-customer simulator |
| **Health Check** | `https://capstone-campaign-response-api.onrender.com/health` | Service and model readiness probe |

## Run Locally

### 1. Streamlit Visual Dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open `http://localhost:8501`.

### 2. FastAPI + Swagger UI Service
```bash
pip install -r fastapi_api/requirements.txt
uvicorn main:app --app-dir fastapi_api --reload --port 8000
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Browser Simulator: `http://127.0.0.1:8000/interactive-tester`

## Deploy to Render (Blueprint)

1. Push this repository to GitHub (`main` branch).
2. Open https://dashboard.render.com/ and click **New +** -> **Blueprint**.
3. Select this GitHub repository — Render will automatically detect `render.yaml` and provision both `capstone-retail-dashboard` and `capstone-campaign-response-api`.
4. Click **Apply** and wait for both builds to finish.

> **Note (Render Free Tier):** Free web services spin down after 15 minutes of inactivity and take ~30–60 seconds to wake on the first request. To stay comfortably within the 512 MB RAM ceiling, Phase 5 charts render from precomputed CSV artifacts while live DistilBERT transformer inference is intentionally disabled in cloud deployment.
