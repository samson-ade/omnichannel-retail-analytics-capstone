"""Omnichannel Retail Customer Analytics & Campaign Intelligence Platform (Phase 6 Universal Dashboard)

This universal decision-support system synthesises the end-to-end Capstone Project across all phases:
- Phase 1: Data Management, Quality Audit, & Retail Seasonality
- Phase 2: Exploratory Data Analysis, Interconnection Mapping, & Customer Segmentation
- Phase 3: Econometric Modeling & Binary Logistic Regression (Inference & Suppressor Effect)
- Phase 4: Machine Learning Benchmarking, Model Tournament, & Feature Importance
- Phase 5: Voice of the Customer — NLP Sentiment Analysis & Theme Extraction
- Phase 6: Operational Campaign Response Engine & Single Customer Simulator
"""
import numpy as np
import pandas as pd

import sys
import warnings
from pathlib import Path

from sklearn.exceptions import InconsistentVersionWarning
import joblib
import streamlit as st

# Suppress version warnings for persisted sklearn models
warnings.filterwarnings("ignore", category= InconsistentVersionWarning)

# Import modular tab renderers and styles from the tabs package
from tabs import (
    apply_custom_styles,
    load_sentiment_pipeline,
    make_predictions,
    render_tab_executive_summary,
    render_tab_journey,
    render_tab1_phase1,
    render_tab2_phase2,
    render_tab3_phase3,
    render_tab4_phase4,
    render_tab5_phase5,
    render_tab6_phase6,
    validate_prediction_data,
)

# Prevent optional dependencies compiled against NumPy 1.x from failing on NumPy 2.x
sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None
sys.modules["xarray"] = None

# Compatibility fixes for NumPy 2.x and legacy dependencies (e.g. xarray, plotly)
if not hasattr(np, "unicode_"):
    np.unicode_ = np.str_
if not hasattr(np, "bytes_"):
    np.bytes_ = bytes

# ---------- Page Configuration ----------
st.set_page_config(
    page_title= "Retail Customer Analytics | Universal Decision Platform",
    page_icon= "🛍️",
    layout= "wide",
    initial_sidebar_state= "expanded"
)

# ---------- Custom CSS Styling ----------
apply_custom_styles()

# ---------- Path Resolution ----------
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR if (APP_DIR / "Phase 1").exists() else APP_DIR.parent

PHASE1_DIR = ROOT_DIR / "Phase 1"
PHASE2_DIR = ROOT_DIR / "Phase 2"
PHASE3_DIR = ROOT_DIR / "Phase 3"
PHASE4_DIR = ROOT_DIR / "Phase 4"
PHASE5_DIR = ROOT_DIR / "Phase 5"
PHASE6_DIR = APP_DIR

EXPECTED_PREDICTORS = [
    "Customer_Sales",
    "Unique_Products",
    "Number_Invoices",
    "nps",
    "n_comp",
    "n_communications",
    "loyalty"
]


# ---------- Data & Model Caching ----------
@st.cache_data
def load_phase1_data():
    data = {}
    p1_subdir = PHASE1_DIR / "import_export_dataframes"

    def _resolve(filename):
        direct = PHASE1_DIR / filename
        if direct.exists():
            return direct
        return p1_subdir / filename

    master_camp_path = _resolve("phase1_master_campaign_response.pkl")
    monthly_path = _resolve("phase1_monthly_summary.pkl")
    day_path = _resolve("phase1_day_summary.pkl")
    shopping_path = _resolve("phase1_shopping_period_summary.pkl")
    hourly_path = _resolve("phase1_hourly_summary.pkl")
    master_feat_path = _resolve("phase1_master_feature.pkl")
    rs_clean_path = _resolve("phase1_data_RS_clean.pkl")

    if master_camp_path.exists():
        data["master_campaign"] = pd.read_pickle(master_camp_path)
    if monthly_path.exists():
        data["monthly_summary"] = pd.read_pickle(monthly_path)
    if day_path.exists():
        data["day_summary"] = pd.read_pickle(day_path)
    if shopping_path.exists():
        data["shopping_period_summary"] = pd.read_pickle(shopping_path)
    if hourly_path.exists():
        data["hourly_summary"] = pd.read_pickle(hourly_path)
    if master_feat_path.exists():
        data["master_feature"] = pd.read_pickle(master_feat_path)
    if rs_clean_path.exists():
        data["rs_clean"] = pd.read_pickle(rs_clean_path)
    return data


@st.cache_data
def load_phase3_data():
    data = {}
    p3_splits = PHASE3_DIR / "data_splits"
    x_train_path = p3_splits / "X_train.joblib"
    y_train_path = p3_splits / "y_train.joblib"
    x_test_path = p3_splits / "X_test.joblib"
    y_test_path = p3_splits / "y_test.joblib"

    if x_train_path.exists():
        data["X_train"] = joblib.load(x_train_path)
    if y_train_path.exists():
        data["y_train"] = joblib.load(y_train_path)
    if x_test_path.exists():
        data["X_test"] = joblib.load(x_test_path)
    if y_test_path.exists():
        data["y_test"] = joblib.load(y_test_path)

    p3_outputs_test = PHASE3_DIR / "phase3_outputs" / "test_results"
    p3_outputs_train = PHASE3_DIR / "phase3_outputs" / "train_results"
    if (p3_outputs_test / "test_auc.joblib").exists():
        data["test_auc"] = joblib.load(p3_outputs_test / "test_auc.joblib")
    if (p3_outputs_train / "train_auc.joblib").exists():
        data["train_auc"] = joblib.load(p3_outputs_train / "train_auc.joblib")
    return data


@st.cache_data
def load_phase4_data():
    data = {}
    cmp_path = PHASE4_DIR / "phase4_models_comparison_result.pkl"
    x_test_path = PHASE4_DIR / "data_splits" / "X_test.joblib"
    y_test_path = PHASE4_DIR / "data_splits" / "y_test.joblib"
    x_train_path = PHASE4_DIR / "data_splits" / "X_train.joblib"
    y_train_path = PHASE4_DIR / "data_splits" / "y_train.joblib"

    if cmp_path.exists():
        data["comparison_results"] = pd.read_pickle(cmp_path)
    if x_test_path.exists():
        data["X_test"] = joblib.load(x_test_path)
    if y_test_path.exists():
        data["y_test"] = joblib.load(y_test_path)
    if x_train_path.exists():
        data["X_train"] = joblib.load(x_train_path)
    if y_train_path.exists():
        data["y_train"] = joblib.load(y_train_path)
    return data


@st.cache_data
def load_phase5_data():
    data = {}
    dist_path = PHASE5_DIR / "sentiment_distribution.csv"
    pos_path = PHASE5_DIR / "positive_review_common_terms.csv"
    neg_path = PHASE5_DIR / "negative_review_common_terms.csv"
    feedback_path = PHASE5_DIR / "customer_feedback_with_sentiment.csv"

    if dist_path.exists():
        data["sentiment_dist"] = pd.read_csv(dist_path)
    if pos_path.exists():
        data["positive_terms"] = pd.read_csv(pos_path)
    if neg_path.exists():
        data["negative_terms"] = pd.read_csv(neg_path)
    if feedback_path.exists():
        data["feedback_df"] = pd.read_csv(feedback_path)
    return data


@st.cache_resource
def load_prediction_model():
    model_path = PHASE6_DIR / "models" / "phase4_rf_model.pkl"
    if not model_path.exists():
        model_path = PHASE4_DIR / "phase4_rf_model.pkl"
    if model_path.exists():
        return joblib.load(model_path)
    return None


# Load cached artifacts
p1_data = load_phase1_data()
p3_data = load_phase3_data()
p4_data = load_phase4_data()
p5_data = load_phase5_data()
rf_model = load_prediction_model()

# ==============================================================================
# DYNAMIC GLOBAL EXECUTIVE METRICS EXTRACTION
# ==============================================================================
m_camp = p1_data.get("master_campaign", pd.DataFrame())
tot_cohort = len(m_camp) if not m_camp.empty else 3834
tot_vars = len(m_camp.columns) if not m_camp.empty else 15
tot_resp = int(m_camp["response"].sum()) if not m_camp.empty else 1555
resp_pct = (tot_resp / tot_cohort * 100) if tot_cohort > 0 else 40.56

tot_sales = 6265047.0
if "monthly_summary" in p1_data and "Sales_Per_Month" in p1_data["monthly_summary"].columns:
    tot_sales = float(p1_data["monthly_summary"]["Sales_Per_Month"].sum())

clean_tx_lines = len(p1_data["rs_clean"]) if "rs_clean" in p1_data else 332664

# Extract Champion Random Forest vs Benchmark Logistic Regression AUC directly from Phase 4 artifact
champ_auc_val = 0.7653
logit_auc_val = 0.6499
if "comparison_results" in p4_data:
    cmp_res = p4_data["comparison_results"]
    rf_m = cmp_res[cmp_res["Model"] == "Random Forest"]
    lr_m = cmp_res[cmp_res["Model"] == "Logistic Regression"]
    if not rf_m.empty and "Test AUC" in rf_m.columns:
        champ_auc_val = float(rf_m["Test AUC"].values[0])
    if not lr_m.empty and "Test AUC" in lr_m.columns:
        logit_auc_val = float(lr_m["Test AUC"].values[0])
auc_lift_val = ((champ_auc_val - logit_auc_val) / logit_auc_val) * 100 if logit_auc_val > 0 else 17.8

rev_count = 964
neg_rev_pct = 49.6
if "sentiment_dist" in p5_data:
    s_dist = p5_data["sentiment_dist"]
    rev_count = int(s_dist["Review_Count"].sum())
    neg_row = s_dist[s_dist["sentiment"] == "Negative"]
    if not neg_row.empty:
        neg_rev_pct = float(neg_row["Percentage"].values[0])


# ==============================================================================
# HERO HEADER & ANALYTICS JOURNEY STEPPER
# ==============================================================================
st.markdown(f"""
<div class="hero-container">
    <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;">
        <div>
            <div class="hero-title">Omnichannel Retail Customer Analytics & Campaign Intelligence Platform</div>
            <div class="hero-subtitle">
                An integrated decision-support system synthesising the UK 2023 retail transaction records **({clean_tx_lines:,}** rows) and January 2024 
                marketing campaign data across all analytical stages: from data hygiene audit and temporal trading rhythms to econometric 
                attribution, machine-learning tournament benchmarking, and operational lead scoring.
            </div>
        </div>
        <div style="background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2); border-radius: 10px; padding: 10px 16px; text-align:right;">
            <div style="font-size: 0.75rem; text-transform: uppercase; color: #a5b4fc; font-weight:700;">Deployment Champion Model</div>
            <div style="font-size: 1.25rem; font-weight: 800; color: #34d399;">Random Forest • Test AUC {champ_auc_val:.4f}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html= True)

# User Journey Flow Stepper
st.markdown("""
<div class="journey-stepper">
    <div class="step-item step-active">
        <span class="step-num">1</span>
        <span>Data Hygiene & Temporal Rhythms</span>
    </div>
    <span class="step-arrow">➔</span>
    <div class="step-item step-active">
        <span class="step-num">2</span>
        <span>Bivariate EDA & Associations</span>
    </div>
    <span class="step-arrow">➔</span>
    <div class="step-item step-active">
        <span class="step-num">3</span>
        <span>Econometric Logit & Suppressor</span>
    </div>
    <span class="step-arrow">➔</span>
    <div class="step-item step-active">
        <span class="step-num">4</span>
        <span>ML Tournament & Synergies</span>
    </div>
    <span class="step-arrow">➔</span>
    <div class="step-item step-active">
        <span class="step-num">5</span>
        <span>Voice of Customer & NLP</span>
    </div>
    <span class="step-arrow">➔</span>
    <div class="step-item step-active">
        <span class="step-num">6</span>
        <span>Operational Lead Simulator</span>
    </div>
</div>
""", unsafe_allow_html= True)

# Global Executive KPI Cards (Dynamically computed from project artifacts)
kpi_c1, kpi_c2, kpi_c3, kpi_c4, kpi_c5 = st.columns(5)
kpi_c1.metric("Targeted Customer Cohort", f"{tot_cohort:,} Profiles", f"100% Cleansed ({tot_vars} Variables)")
kpi_c2.metric("Annual Cleansed Sales", f"€{tot_sales:,.0f}", f"{clean_tx_lines:,} Valid Lines (IRE)")
kpi_c3.metric("Baseline Response Rate", f"{resp_pct:.2f}%", f"{tot_resp:,} Responders (Benchmark)")
kpi_c4.metric("Champion Test Discrimination", f"{champ_auc_val:.4f} AUC", f"Tuned Random Forest (+{auc_lift_val:.1f}%)")
kpi_c5.metric("Customer Reviews Analysed", f"{rev_count:,} Reviews", f"{neg_rev_pct:.1f}% Negative Themes")

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html= True)

# ==============================================================================
# MAIN NAVIGATION TABS
# ==============================================================================
tab_exec, tab_journey, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "💡 Project Overview & High-Value Insights",
    "🗺️ Conceptual Framework & Variable Flow",
    "📁 Phase 1: Data Management & Temporal Series",
    "📊 Phase 2: Exploratory Data Analysis & Associations",
    "📈 Phase 3: Econometric Modeling & Suppressor Paradox",
    "🤖 Phase 4: Machine Learning Tournament & Benchmark",
    "💬 Phase 5: Voice of the Customer & Feedback NLP",
    "🚀 Phase 6: Operational Scoring Engine & Simulator"
])

with tab_exec:
    render_tab_executive_summary(p1_data, p3_data, p4_data, p5_data, rf_model)

with tab_journey:
    render_tab_journey(p1_data, EXPECTED_PREDICTORS)

with tab1:
    render_tab1_phase1(p1_data)

with tab2:
    render_tab2_phase2(p1_data)

with tab3:
    render_tab3_phase3(p1_data, p3_data)

with tab4:
    render_tab4_phase4(p4_data, rf_model)

with tab5:
    render_tab5_phase5(p5_data, load_sentiment_pipeline, p1_data= p1_data)

with tab6:
    render_tab6_phase6(rf_model, p4_data, EXPECTED_PREDICTORS, p1_data= p1_data)

# ---------- Footer ----------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; font-size: 0.85rem;'>"
    "Omnichannel Retail Customer Analytics & Campaign Intelligence Platform • "
    "Capstone Project • Developed by Oluwaseyi Adefule"
    "</div>",
    unsafe_allow_html= True
)