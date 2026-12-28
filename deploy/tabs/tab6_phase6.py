"""Tab 6: Phase 6 — Operational Campaign Targeting Engine & Simulator."""

import numpy as np
import pandas as pd
import plotly.express as px

import plotly.graph_objects as go
import streamlit as st
from .styles import CHART_PALETTE, apply_chart_theme


def validate_single_input(raw_val, field_name, min_val, max_val, is_integer= False):
    """Validate a single user input against numerical symbol, type, and range rules.
    
    Returns:
        (valid_val, error_message)
    """
    if raw_val is None or str(raw_val).strip() == "":
        return None, f"**{field_name}** cannot be empty. Please enter a valid number between {min_val:,.0f} and {max_val:,.0f}."

    val_str = str(raw_val).strip()

    # Strip permissible display symbols (currency, commas)
    cleaned_str = val_str.replace("€", "").replace("€", "").replace(",", "").strip()

    try:
        val_float = float(cleaned_str)
    except ValueError:
        return None, f"**{field_name}**: Invalid symbol or non-numeric input detected (`{val_str}`). Only numeric digits are permitted."

    if np.isnan(val_float) or np.isinf(val_float):
        return None, f"**{field_name}**: Non-finite numerical value entered."

    if is_integer:
        if not val_float.is_integer():
            return None, f"**{field_name}**: Must be a whole number (integer). Decimals (`{val_str}`) are not permitted for this discrete count metric."
        val = int(val_float)
    else:
        val = float(val_float)

    if val < min_val or val > max_val:
        return None, f"**{field_name}**: Value `{val:,.2f}` is out of the allowable toggle parameter range [{min_val:,.0f} – {max_val:,.0f}]. Please adjust your value."

    return val, None


def validate_prediction_data(uploaded_data, expected_predictors):
    """
    Validate customer input dataframe following Phase 6 strict integrity rules.
    
    In accordance with Phase 6 deployment philosophy, missing predictors are never 
    silently invented or imputed, as automatic replacement alters behavioral meaning.
    """
    prediction_data = uploaded_data.copy()
    missing_columns = [col for col in expected_predictors if col not in prediction_data.columns]
    if missing_columns:
        raise ValueError(f"Input data integrity error: missing required predictor columns: {missing_columns}")

    prediction_data = prediction_data[expected_predictors].copy()
    for col in expected_predictors:
        prediction_data[col] = pd.to_numeric(prediction_data[col], errors="coerce")

    missing_values = prediction_data.isnull().sum()
    cols_with_na = missing_values[missing_values > 0]
    if not cols_with_na.empty:
        raise ValueError(
            "Input data contains non-numeric or missing values. "
            "In accordance with Phase 6 deployment principles, values are not silently imputed:\n"
            + cols_with_na.to_string()
        )

    if not np.isfinite(prediction_data.to_numpy(dtype= float)).all():
        raise ValueError("Predictors contain non-finite numbers (NaN or Inf).")

    return prediction_data


def make_predictions(model, prediction_data):
    """Generate model-estimated conditional probabilities P(Y=1|X) and targeting tiers."""
    predicted_class = model.predict(prediction_data)
    model_classes = list(model.classes_)
    if 1 not in model_classes:
        raise ValueError("Model does not contain response class 1.")

    response_position = model_classes.index(1)
    probabilities = model.predict_proba(prediction_data)
    response_probability = probabilities[:, response_position]

    results = pd.DataFrame({
        "Predicted_Response": predicted_class,
        "Response_Probability": response_probability,
        "Response_Probability_Percent": np.round(response_probability * 100, 2)
    })
    results["Predicted_Response_Label"] = results["Predicted_Response"].map({
        0: "No Response Expected (Class 0)",
        1: "Will Respond Likely (Class 1)"
    })

    def get_tier(prob):
        if prob >= 0.60:
            return "High Priority (≥60%)"
        elif prob >= 0.40:
            return "Medium Opportunity (40-59%)"
        else:
            return "Low Priority (<40%)"

    results["Targeting_Tier"] = results["Response_Probability"].apply(get_tier)
    return results


def render_tab6_phase6(rf_model, p4_data, expected_predictors, p1_data= None):
    """Render the Phase 6 Operational Campaign Targeting Engine & Simulator tab."""
    st.markdown("""
    <div class="ui-card">
        <div class="ui-card-header">
            <span>Stage 6: Operational Campaign Targeting Engine & Scenario Simulator</span>
        </div>
        <div class="ui-card-sub">
            Operational deployment of the champion Random Forest estimator preserved from Phase 4. 
            Scores customer records in batch or tests real-time behavioral adjustments using the interactive what-if simulator.
        </div>
    </div>
    """, unsafe_allow_html= True)

    if rf_model is None:
        st.error("Deployment Error: Champion model 'phase4_rf_model.pkl' not found.")
        return

    # Deployment Philosophy Note
    st.markdown(r"""
    <div class="takeaway-box">
        <div class="takeaway-title">Phase 6 Deployment Philosophy: Development vs Deployment Distinction</div>
        In strict adherence to the project brief, the machine learning model is <b>preserved as fitted during Phase 4</b> 
        and loaded directly from the models repository. The model is <b>never refitted in deployment</b>. 
        Predicted probabilities represent <i>model-estimated likelihoods P(Y=1 \mid X)</i>, not guaranteed conversions, 
        and input data is validated strictly without silent imputation.
    </div>
    """, unsafe_allow_html= True)

    engine_mode = st.radio(
        "Select Operational Mode:",
        ["Single Customer Scenario Simulator (What-If Analysis)", "Batch Cohort Scoring Pipeline (CSV Upload)"],
        horizontal= True
    )

    # ==========================================================================
    # MODE 1: SINGLE CUSTOMER WHAT-IF SIMULATOR
    # ==========================================================================
    if "Single Customer" in engine_mode:
        st.subheader("1. Interactive Single Customer Behavioral Simulator")
        st.write(
            "Select a pre-configured customer archetype or adjust behavioral parameters to inspect "
            "how the champion Random Forest model alters its estimated response probability in real time:"
        )

        # Archetype Preset Buttons
        st.markdown("**Quick-Select Customer Archetype Presets:**")
        preset_cols = st.columns(4)

        if "sim_sales" not in st.session_state:
            st.session_state.sim_sales = 1500.0
            st.session_state.sim_products = 45
            st.session_state.sim_invoices = 4
            st.session_state.sim_nps = 8
            st.session_state.sim_loyalty = 1
            st.session_state.sim_comp = 0
            st.session_state.sim_comm = 6

        if preset_cols[0].button("VIP Brand Advocate"):
            st.session_state.sim_sales = 4500.0
            st.session_state.sim_products = 95
            st.session_state.sim_invoices = 5
            st.session_state.sim_nps = 10
            st.session_state.sim_loyalty = 1
            st.session_state.sim_comp = 0
            st.session_state.sim_comm = 8
            st.rerun()

        if preset_cols[1].button("Frustrated High-Spender"):
            st.session_state.sim_sales = 6000.0
            st.session_state.sim_products = 110
            st.session_state.sim_invoices = 7
            st.session_state.sim_nps = 2
            st.session_state.sim_loyalty = 1
            st.session_state.sim_comp = 4
            st.session_state.sim_comm = 4
            st.rerun()

        if preset_cols[2].button("Frequent Bargain Hunter"):
            st.session_state.sim_sales = 550.0
            st.session_state.sim_products = 25
            st.session_state.sim_invoices = 18
            st.session_state.sim_nps = 7
            st.session_state.sim_loyalty = 0
            st.session_state.sim_comp = 1
            st.session_state.sim_comm = 3
            st.rerun()

        if preset_cols[3].button("Disengaged Churn Risk"):
            st.session_state.sim_sales = 150.0
            st.session_state.sim_products = 8
            st.session_state.sim_invoices = 2
            st.session_state.sim_nps = 3
            st.session_state.sim_loyalty = 0
            st.session_state.sim_comp = 2
            st.session_state.sim_comm = 1
            st.rerun()

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html= True)

        st.markdown("""
        <div style="background: rgba(79, 70, 229, 0.05); border-left: 4px solid #4f46e5; padding: 12px 16px; border-radius: 8px; font-size: 0.88rem; color: #1e1b4b; line-height: 1.5; margin-bottom: 16px;">
            <b>Interactive Visual Range Sliders with Boundary Enforcement & Dynamic Real-Time Feedback:</b> 
            Adjust customer behavioral parameters using the sliders below, or click/double-click the numerical value on any slider to type exact numbers. 
            All values are strictly constrained to valid domain ranges, with real-time validated behavioral status indicators updating dynamically.
        </div>
        """, unsafe_allow_html= True)

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown("##### Transactional Scale")
            sim_sales = st.slider(
                "Net Customer Spend (€) [Allocated Range: €0 – €25,000]:",
                min_value= 0.0,
                max_value= 25000.0,
                value= float(st.session_state.sim_sales),
                step= 50.0,
                help= "Adjust net customer expenditure. Click/double-click value to type exact amount within bounds."
            )
            spend_tag = "High-Value VIP" if sim_sales >= 3000 else ("Mid-Tier Spend" if sim_sales >= 1000 else "Baseline Spend")
            st.caption(f"✓ Validated Spend: €{sim_sales:,.2f} • {spend_tag}")

            sim_products = st.slider(
                "Unique Products Purchased [Allocated Range: 1 – 300 items]:",
                min_value= 1,
                max_value= 300,
                value= int(st.session_state.sim_products),
                step= 1,
                help= "Adjust catalog breadth and variety purchased across shopping visits."
            )
            prod_tag = "Broad Catalog Variety" if sim_products >= 50 else "Focused Basket"
            st.caption(f"✓ Validated Products: {sim_products:,} items • {prod_tag}")

            sim_invoices = st.slider(
                "Invoicing Occasions Generated [Allocated Range: 1 – 50 orders]:",
                min_value= 1,
                max_value= 50,
                value= int(st.session_state.sim_invoices),
                step= 1,
                help= "Adjust total invoice transactions (classical suppressor effect)."
            )
            inv_tag = "High Frequency (Suppressor Drag)" if sim_invoices >= 6 else "Consolidated Order Cadence"
            st.caption(f"✓ Validated Invoices: {sim_invoices:,} orders • {inv_tag}")

        with sc2:
            st.markdown("##### Attitudinal & Programme Affinity")
            sim_nps = st.slider(
                "Net Promoter Score (NPS) [Allocated Range: 0 – 10]:",
                min_value= 0,
                max_value= 10,
                value= int(st.session_state.sim_nps),
                step= 1,
                help= "Adjust advocacy score from 0 (Detractor) to 10 (Promoter)."
            )
            nps_lbl = "Promoter (9–10)" if sim_nps >= 9 else ("Passive (7–8)" if sim_nps >= 7 else "Detractor (0–6)")
            st.caption(f"✓ Validated NPS: {sim_nps} ({nps_lbl})")

            sim_loyalty = st.radio(
                "Loyalty Status [1 = Member, 0 = Non-Member]:",
                [1, 0],
                index= 0 if st.session_state.sim_loyalty == 1 else 1,
                format_func= lambda x: "Yes (Enrolled Member)" if x == 1 else "No (Non-Member)",
                horizontal= True,
                help= "Select customer loyalty programme membership status."
            )
            loy_lbl = "Enrolled Member (+15.3% Conversion Lift)" if sim_loyalty == 1 else "Non-Member (Standard Cohort Baseline)"
            st.caption(f"✓ Validated Status: {loy_lbl}")

        with sc3:
            st.markdown("##### Service Friction & Outreach")
            sim_comp = st.slider(
                "Prior Recorded Complaints [Allocated Range: 0 – 10 complaints]:",
                min_value= 0,
                max_value= 10,
                value= int(st.session_state.sim_comp),
                step= 1,
                help= "Adjust recorded service tickets/complaints."
            )
            fric_lbl = "Elevated Friction (Temporary Marketing Freeze)" if sim_comp >= 2 else "Normal Operational Status"
            st.caption(f"✓ Validated Complaints: {sim_comp} recorded • {fric_lbl}")

            sim_comm = st.slider(
                "Communications Received [Allocated Range: 0 – 20 touchpoints]:",
                min_value= 0,
                max_value= 20,
                value= int(st.session_state.sim_comm),
                step= 1,
                help= "Adjust marketing touches received in preceding 3 months."
            )
            comm_lbl = "High Touchpoint Density" if sim_comm >= 6 else "Standard Outreach"
            st.caption(f"✓ Validated Communications: {sim_comm} touchpoints • {comm_lbl}")

        # Keep session state in sync
        st.session_state.sim_sales = sim_sales
        st.session_state.sim_products = sim_products
        st.session_state.sim_invoices = sim_invoices
        st.session_state.sim_nps = sim_nps
        st.session_state.sim_loyalty = sim_loyalty
        st.session_state.sim_comp = sim_comp
        st.session_state.sim_comm = sim_comm

        sim_input = pd.DataFrame([{
            "Customer_Sales": sim_sales,
            "Unique_Products": sim_products,
            "Number_Invoices": sim_invoices,
            "nps": sim_nps,
            "n_comp": sim_comp,
            "n_communications": sim_comm,
            "loyalty": sim_loyalty
        }])

        sim_prob = rf_model.predict_proba(sim_input)[0][1]
        sim_class = int(sim_prob >= 0.50)

        st.markdown("---")
        st.subheader("Simulated Conversion Probability & Prescriptive Action Plan")
        out1, out2 = st.columns([1, 1])

        with out1:
            fig_gauge = go.Figure(go.Indicator(
                mode= "gauge+number",
                value= sim_prob * 100,
                domain= {'x': [0, 1], 'y': [0, 1]},
                title= {'text': "Estimated Response Probability P(Y=1|X)", 'font': {'size': 18}},
                number= {'suffix': "%", 'font': {'size': 38}},
                gauge= {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': CHART_PALETTE["primary"]},
                    'steps': [
                        {'range': [0, 40], 'color': 'rgba(148, 163, 184, 0.22)'},
                        {'range': [40, 60], 'color': 'rgba(245, 158, 11, 0.22)'},
                        {'range': [60, 100], 'color': 'rgba(79, 70, 229, 0.22)'}
                    ],
                    'threshold': {'line': {'color': CHART_PALETTE["primary_dark"], 'width': 4}, 'thickness': 0.75, 'value': 50}
                }
            ))
            fig_gauge = apply_chart_theme(fig_gauge, height= 340, show_legend= False)
            fig_gauge.update_layout(margin= dict(l= 50, r= 50, t= 50, b= 50))
            st.plotly_chart(fig_gauge, use_container_width= True)

        with out2:
            if sim_prob >= 0.60:
                st.markdown(f"""
                <div class="rec-high">
                    HIGH-PRIORITY CAMPAIGN TARGET (Estimated Probability: {sim_prob*100:.1f}%)<br>
                    <span style="font-size:0.9rem; font-weight:400;">
                    • <b>Action:</b> Deploy personalised VIP promotional offer via primary digital channel.<br>
                    • <b>Merchandising:</b> Recommend tailored cross-category product bundles matching historic breadth.<br>
                    • <b>Incentive:</b> Offer premium expedited dispatch to reinforce existing brand advocacy.
                    </span>
                </div>
                """, unsafe_allow_html= True)
            elif sim_prob >= 0.40:
                st.markdown(f"""
                <div class="rec-med">
                    MODERATE OPPORTUNITY COHORT (Estimated Probability: {sim_prob*100:.1f}%)<br>
                    <span style="font-size:0.9rem; font-weight:400;">
                    • <b>Action:</b> Target via automated low-cost digital marketing and scheduled email campaigns.<br>
                    • <b>Conversion Test:</b> A/B test minimum spend thresholds (€10 off €60) to stimulate consolidated orders.<br>
                    • <b>Affinity:</b> If currently a non-member, provide one-click loyalty enrollment incentive.
                    </span>
                </div>
                """, unsafe_allow_html= True)
            else:
                st.markdown(f"""
                <div class="rec-low">
                    SUPPRESS FROM PAID CAMPAIGN (Estimated Probability: {sim_prob*100:.1f}%)<br>
                    <span style="font-size:0.9rem; font-weight:400;">
                    • <b>Action:</b> Suppress from paid promotions to eliminate budget waste and avoid customer fatigue.<br>
                    • <b>Service Intervention:</b> Prior complaint count is {sim_comp}; resolve underlying delivery or billing friction before marketing outreach.<br>
                    • <b>Timing:</b> Re-evaluate targeting eligibility after positive resolution of service inquiries.
                    </span>
                </div>
                """, unsafe_allow_html= True)

            st.write(f"**Classification Decision (0.50 Threshold):** {'Class 1 (Response Likely)' if sim_class == 1 else 'Class 0 (No Response Expected)'}")
            st.write(f"**Attitudinal NPS Category:** {'Promoter (9–10)' if sim_nps >= 9 else ('Passive (7–8)' if sim_nps >= 7 else 'Detractor (0–6)')}")
            st.write(f"**Service Friction Flag:** {'Elevated Friction (Support Outreach Needed)' if sim_comp >= 2 else 'Normal Operational Status'}")

    # ==========================================================================
    # MODE 2: BATCH COHORT SCORING PIPELINE
    # ==========================================================================
    else:
        st.subheader("2. Batch Customer Cohort Scoring Pipeline")
        n_test_batch = len(p4_data.get("X_test", [])) if p4_data else 767
        st.write(
            f"Upload an external CSV containing the seven customer predictor features, or evaluate the "
            f"held-out test partition ({n_test_batch:,} records) preserved from Phase 4:"
        )

        b_c1, b_c2 = st.columns(2)
        with b_c1:
            up_file = st.file_uploader("Upload customer CSV file for batch inference:", type= ["csv"])
        with b_c2:
            use_sample = st.checkbox(f"Or evaluate Phase 4 Test Split Partition ({n_test_batch:,} records)", value= False if up_file else True)

        batch_df = None
        if up_file:
            try:
                batch_df = pd.read_csv(up_file)
                st.success(f"CSV uploaded successfully ({len(batch_df):,} customer records).")
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
        elif use_sample and "X_test" in p4_data:
            batch_df = p4_data["X_test"].copy()
            if "y_test" in p4_data:
                batch_df["Historical_Actual_Response"] = p4_data["y_test"].values
            st.info(f"Loaded held-out test partition ({len(batch_df):,} customer records).")

        if batch_df is not None:
            try:
                clean_preds = validate_prediction_data(batch_df, expected_predictors)
                scores = make_predictions(rf_model, clean_preds)
                scored_leads = pd.concat([batch_df.reset_index(drop= True), scores.reset_index(drop= True)], axis= 1)

                st.markdown("### Scored Cohort Summary Metrics")
                tot = len(scored_leads)
                resp_cnt = int((scored_leads["Predicted_Response"] == 1).sum())
                avg_prob = scored_leads["Response_Probability_Percent"].mean()
                high_cnt = int((scored_leads["Response_Probability"] >= 0.60).sum())

                benchmark_rr = 40.56
                if p1_data and "master_campaign" in p1_data and "response" in p1_data["master_campaign"].columns:
                    benchmark_rr = float(p1_data["master_campaign"]["response"].mean() * 100)

                bk1, bk2, bk3, bk4 = st.columns(4)
                bk1.metric("Evaluated Profiles", f"{tot:,}")
                bk2.metric("Predicted Responders", f"{resp_cnt:,}", f"{(resp_cnt/tot)*100:.1f}% Predicted Rate")
                bk3.metric("High-Priority Tier (≥60%)", f"{high_cnt:,}", "VIP Target Segment")
                bk4.metric("Mean Estimated Probability", f"{avg_prob:.2f}%", f"Benchmark: {benchmark_rr:.2f}%")

                bh1, bh2 = st.columns(2)
                with bh1:
                    fig_hist = px.histogram(
                        scored_leads,
                        x="Response_Probability_Percent",
                        color="Predicted_Response_Label",
                        nbins=25,
                        title="Predicted Response Probability Distribution",
                        color_discrete_map=CHART_PALETTE["binary_response"]
                    )
                    fig_hist = apply_chart_theme(fig_hist, height= 360)
                    st.plotly_chart(fig_hist, use_container_width= True)
                with bh2:
                    tier_df = scored_leads["Targeting_Tier"].value_counts().reset_index()
                    tier_df.columns = ["Tier", "Count"]
                    fig_tier_pie = px.pie(
                        tier_df,
                        names= "Tier",
                        values= "Count",
                        hole= 0.60,
                        title= "Targeting Priority Segmentation",
                        color= "Tier",
                        color_discrete_map= CHART_PALETTE["targeting_tiers"]
                    )
                    fig_tier_pie = apply_chart_theme(fig_tier_pie, height= 360, is_pie= True)
                    st.plotly_chart(fig_tier_pie, use_container_width= True)

                st.subheader("Ranked Targeting Priority Lead Table")
                ranked = scored_leads.sort_values("Response_Probability", ascending= False).reset_index(drop= True)
                st.dataframe(ranked, use_container_width= True)

                st.download_button(
                    label= "Download Scored Leads CSV",
                    data= ranked.to_csv(index= False),
                    file_name= "campaign_response_ranked_leads.csv",
                    mime= "text/csv"
                )

            except Exception as e:
                st.error(f"Inference pipeline error: {e}")
