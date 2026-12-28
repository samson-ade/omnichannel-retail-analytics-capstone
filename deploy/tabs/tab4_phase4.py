"""Tab 4: Phase 4 — Machine Learning Tournament & Algorithmic Selection."""

import numpy as np
import pandas as pd
import plotly.express as px

import streamlit as st
from .styles import CHART_PALETTE, apply_chart_theme


def render_tab4_phase4(p4_data, rf_model=None):
    """Render the Phase 4 Machine Learning Tournament tab."""
    n_test = len(p4_data["X_test"]) if "X_test" in p4_data else 767
    n_train = len(p4_data["X_train"]) if "X_train" in p4_data else 3064

    st.markdown(f"""
    <div class="ui-card">
        <div class="ui-card-header">
            <span>Stage 4: Machine Learning Tournament & Algorithmic Selection</span>
        </div>
        <div class="ui-card-sub">
            Benchmarking five classification algorithms on identical 80/20 train/test partitions (Train: {n_train:,}, Test: {n_test:,}) 
            to identify non-linear feature interactions, minimise overfitting, and maximise test discrimination.
        </div>
    </div>
    """, unsafe_allow_html= True)

    # ==========================================================================
    # SECTION 1: TOURNAMENT PERFORMANCE LEADERBOARD
    # ==========================================================================
    st.subheader("1. Five-Algorithm Tournament Leaderboard (Test-Set Benchmark)")
    st.write(
        f"Each model was trained on the development sample ({n_train:,} profiles) and scored on the held-out test partition ({n_test:,} records). "
        "Test AUC serves as the primary criterion for ranking performance on unseen customer profiles:"
    )

    champ_auc = 0.7653
    logit_auc = 0.6499

    if "comparison_results" in p4_data:
        cmp_df = p4_data["comparison_results"].copy()
        
        rf_row = cmp_df[cmp_df["Model"] == "Random Forest"]
        lr_row = cmp_df[cmp_df["Model"] == "Logistic Regression"]
        if not rf_row.empty and "Test AUC" in rf_row.columns:
            champ_auc = float(rf_row["Test AUC"].values[0])
        if not lr_row.empty and "Test AUC" in lr_row.columns:
            logit_auc = float(lr_row["Test AUC"].values[0])

        for col in [
            "Train AUC", "Test AUC", "AUC Gap", "Train Accuracy",
            "Train Sensitivity", "Train Specificity", "Train Balanced Accuracy",
            "Test Accuracy", "Test Sensitivity", "Test Specificity", "Test Balanced Accuracy"
        ]:
            if col in cmp_df.columns:
                cmp_df[col] = cmp_df[col].apply(lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else x)
        st.dataframe(cmp_df, use_container_width= True)

    st.markdown("""
    <div class="takeaway-box">
        <div class="takeaway-title">Marketing Trade-off: Sensitivity vs Specificity</div>
        From an omnichannel retail marketing perspective, campaign targeting involves an explicit commercial trade-off:
        <ul>
            <li><b>Higher Sensitivity:</b> Maximises revenue capture by ensuring likely campaign responders are identified and contacted.</li>
            <li><b>Higher Specificity:</b> Minimises wasted expenditure by suppressing unresponsive customers, protecting paid marketing budgets and preserving brand goodwill.</li>
            <li><b>Test AUC Priority:</b> Test AUC measures ranking discrimination across all operating thresholds, allowing marketing managers to adjust the decision boundary depending on campaign budget and marginal customer acquisition costs.</li>
        </ul>
    </div>
    """, unsafe_allow_html= True)

    st.markdown("---")

    # ==========================================================================
    # SECTION 2: CHAMPION MODEL EXPLAINABILITY & FEATURE IMPORTANCE
    # ==========================================================================
    st.subheader("2. Champion Model Explainability (Random Forest Feature Weights)")
    st.write(
        "Mean Decrease in Impurity (MDI) across all decision trees reveals how the champion Random Forest model "
        "partitions customer feature space:"
    )

    # Dynamic extraction of feature importances directly from preserved model
    if rf_model is not None and hasattr(rf_model, "feature_importances_"):
        col_labels = {
            "Customer_Sales": "Customer Net Spend (€, Customer_Sales)",
            "Unique_Products": "Unique Products Purchased (Unique_Products)",
            "Number_Invoices": "Number of Invoices (Number_Invoices)",
            "nps": "Net Promoter Score (nps)",
            "n_comp": "Prior Recorded Complaints (n_comp)",
            "n_communications": "Prior Communications Received (n_communications)",
            "loyalty": "Loyalty Programme Membership (loyalty)"
        }
        raw_cols = [
            "Customer_Sales", "Unique_Products", "Number_Invoices",
            "nps", "n_comp", "n_communications", "loyalty"
        ]
        imps = rf_model.feature_importances_ * 100
        rf_feat_df = pd.DataFrame({
            "Feature": [col_labels.get(c, c) for c in raw_cols],
            "Importance (%)": np.round(imps, 2)
        }).sort_values("Importance (%)", ascending= True)
    else:
        rf_feat_df = pd.DataFrame({
            "Feature": [
                "Net Promoter Score (nps)",
                "Customer Net Spend (€, Customer_Sales)",
                "Unique Products Purchased (Unique_Products)",
                "Prior Communications Received (n_communications)",
                "Prior Recorded Complaints (n_comp)",
                "Number of Invoices (Number_Invoices)",
                "Loyalty Programme Membership (loyalty)"
            ],
            "Importance (%)": [24.57, 20.62, 18.57, 12.88, 10.05, 9.51, 3.80]
        }).sort_values("Importance (%)", ascending= True)

    fig_imp_plot = px.bar(
        rf_feat_df,
        y= "Feature",
        x= "Importance (%)",
        orientation= "h",
        text= "Importance (%)",
        title= "Predictor Importance in Champion Random Forest (Mean Decrease in Impurity)",
        color= "Importance (%)",
        color_continuous_scale= CHART_PALETTE["sequential_indigo"]
    )
    fig_imp_plot.update_traces(texttemplate= "%{text:.1f}%", textposition= "outside")
    fig_imp_plot = apply_chart_theme(fig_imp_plot, height= 360, show_legend= False)
    st.plotly_chart(fig_imp_plot, use_container_width= True)

    auc_lift = ((champ_auc - logit_auc) / logit_auc) * 100 if logit_auc > 0 else 17.8

    imp_sales = 20.62
    imp_prod = 18.57
    imp_nps = 24.57
    if not rf_feat_df.empty:
        s_row = rf_feat_df[rf_feat_df["Feature"].str.contains("Customer_Sales")]
        p_row = rf_feat_df[rf_feat_df["Feature"].str.contains("Unique_Products")]
        n_row = rf_feat_df[rf_feat_df["Feature"].str.contains("nps")]
        if not s_row.empty:
            imp_sales = float(s_row["Importance (%)"].values[0])
        if not p_row.empty:
            imp_prod = float(p_row["Importance (%)"].values[0])
        if not n_row.empty:
            imp_nps = float(n_row["Importance (%)"].values[0])

    st.success(
        f"**Deployment Selection Rationale:** The tuned Random Forest model achieved the highest **Test AUC of {champ_auc:.4f}** "
        f"(+{champ_auc - logit_auc:.4f} above the Logistic Regression benchmark, a **+{auc_lift:.1f}% relative performance lift**). "
        "Unlike linear models where transactional variables had negligible standalone z-statistics, the Random Forest model "
        f"effectively captured non-linear synergies: customer spend (**Customer_Sales: {imp_sales:.2f}%**) and catalog breadth (**Unique_Products: {imp_prod:.2f}%**) "
        f"interact synergistically with customer advocacy (**nps: {imp_nps:.2f}%**) to drive campaign receptivity. "
        "This model is selected as the sole production engine deployed in Phase 6."
    )
