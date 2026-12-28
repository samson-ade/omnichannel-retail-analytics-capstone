"""Tab 0: Conceptual Framework & Variable Flow (Core User Journey & Interrelationships)."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import streamlit as st
from .styles import CHART_PALETTE, apply_chart_theme


def render_tab_journey(p1_data, expected_predictors):
    """Render the Conceptual Framework & Variable Flow tab."""
    st.markdown("""
    <div class="ui-card">
        <div class="ui-card-header">
            <span>Conceptual Framework: Independent Predictors → Campaign Response Target</span>
        </div>
        <div class="ui-card-sub">
            Systematic mapping of how seven customer-level independent variables interact across behavioral, attitudinal, 
            and operational dimensions to influence the campaign conversion outcome: <code>Response</code>.
        </div>
    </div>
    """, unsafe_allow_html= True)

    m_camp = p1_data.get("master_campaign", pd.DataFrame())
    n_cohort = len(m_camp) if not m_camp.empty else 3834
    n_resp = int(m_camp["response"].sum()) if not m_camp.empty else 1555
    resp_rate = (n_resp / n_cohort * 100) if n_cohort > 0 else 40.56

    # 1. Variable Taxonomy Cards
    tax_c1, tax_c2, tax_c3 = st.columns(3)
    with tax_c1:
        st.markdown(rf"""
        **Dependent Target Variable ($Y$):**
        - `response`: Binary campaign outcome ($1$ = Responded positively to January 2024 marketing campaign, $0$ = No response).
        - Baseline class balance: **{resp_rate:.2f}% Responders** ({n_resp:,} of {n_cohort:,} customers), establishing the performance benchmark for all predictive modeling.
        - Modeled conditionally as response probability $P(Y=1 \mid X)$.
        """)
    with tax_c2:
        st.markdown("""
        **Attitudinal & Relationship Predictors ($X$):**
        - `nps`: Net Promoter Score ($0$–$10$ ordinal advocacy metric).
        - `loyalty`: Customer loyalty programme membership (Binary $0$/$1$).
        - `n_communications`: Prior marketing and operational touchpoints ($3$ months preceding campaign).
        """)
    with tax_c3:
        st.markdown("""
        **Operational & Transactional Predictors ($X$):**
        - `n_comp`: Prior recorded complaints (Operational friction).
        - `Customer_Sales`: Net monetary spend (€, Feature 1).
        - `Unique_Products`: Catalog variety purchased (Feature 2).
        - `Number_Invoices`: Invoicing occasions (Feature 3, suppressor).
        """)

    st.markdown("---")

    # 2. Customer Cohort Flow (Sankey Diagram)
    st.subheader("1. Customer Flow from Behavioral Attributes to Campaign Response")
    st.write(
        "Trace how customers in differing attitudinal states (Promoter vs Passive vs Detractor, Loyalty Member vs Non-Member) "
        "flow through service touchpoints into the final campaign response outcome:"
    )

    if not m_camp.empty:
        # Dynamic calculations for Sankey flows from master_campaign
        prom_mask = m_camp["nps"] >= 9
        nps_prom_r = int((prom_mask & (m_camp["response"] == 1)).sum())
        nps_prom_nr = int((prom_mask & (m_camp["response"] == 0)).sum())

        pas_mask = (m_camp["nps"] >= 7) & (m_camp["nps"] < 9)
        nps_pas_r = int((pas_mask & (m_camp["response"] == 1)).sum())
        nps_pas_nr = int((pas_mask & (m_camp["response"] == 0)).sum())

        det_mask = m_camp["nps"] < 7
        nps_det_r = int((det_mask & (m_camp["response"] == 1)).sum())
        nps_det_nr = int((det_mask & (m_camp["response"] == 0)).sum())

        loy_mask = m_camp["loyalty"] == 1
        loy_r = int((loy_mask & (m_camp["response"] == 1)).sum())
        loy_nr = int((loy_mask & (m_camp["response"] == 0)).sum())
        nonloy_r = int((~loy_mask & (m_camp["response"] == 1)).sum())
        nonloy_nr = int((~loy_mask & (m_camp["response"] == 0)).sum())

        fric_low_mask = m_camp["n_comp"] <= 1
        fric_low_r = int((fric_low_mask & (m_camp["response"] == 1)).sum())
        fric_low_nr = int((fric_low_mask & (m_camp["response"] == 0)).sum())
        fric_hi_mask = m_camp["n_comp"] >= 2
        fric_hi_r = int((fric_hi_mask & (m_camp["response"] == 1)).sum())
        fric_hi_nr = int((fric_hi_mask & (m_camp["response"] == 0)).sum())

        sources = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
        targets = [7, 7, 8, 7, 8, 7, 8, 7, 8, 7, 8, 7, 8]
        values = [
            nps_prom_r, nps_pas_r, nps_pas_nr, nps_det_r, nps_det_nr,
            loy_r, loy_nr, nonloy_r, nonloy_nr,
            fric_low_r, fric_low_nr, fric_hi_r, fric_hi_nr
        ]

        if nps_prom_nr > 0:
            sources.insert(1, 0)
            targets.insert(1, 8)
            values.insert(1, nps_prom_nr)

        sankey_fig = go.Figure(data=[go.Sankey(
            node= dict(
                pad= 18,
                thickness= 22,
                line= dict(color= "#0f172a", width= 0.5),
                label= [
                    f"NPS Promoters 9-10 (n={nps_prom_r + nps_prom_nr})",
                    f"NPS Passives 7-8 (n={nps_pas_r + nps_pas_nr})",
                    f"NPS Detractors 0-6 (n={nps_det_r + nps_det_nr})",
                    f"Loyalty Members (n={loy_r + loy_nr})",
                    f"Non-Members (n={nonloy_r + nonloy_nr})",
                    f"Low Friction ≤1 Comp (n={fric_low_r + fric_low_nr})",
                    f"High Friction ≥2 Comp (n={fric_hi_r + fric_hi_nr})",
                    f"Responded Y=1 (n={n_resp:,})",
                    f"No Response Y=0 (n={n_cohort - n_resp:,})"
                ],
                color= [
                    CHART_PALETTE["success"],
                    CHART_PALETTE["warning"],
                    CHART_PALETTE["danger"],
                    CHART_PALETTE["primary"],
                    CHART_PALETTE["neutral"],
                    "#06b6d4",
                    "#ec4899",
                    CHART_PALETTE["success"],
                    CHART_PALETTE["danger"]
                ]
            ),
            link= dict(
                source= sources,
                target= targets,
                value= values,
                color= [
                    "rgba(16, 185, 129, 0.4)", "rgba(245, 158, 11, 0.4)", "rgba(239, 68, 68, 0.25)",
                    "rgba(245, 158, 11, 0.4)", "rgba(239, 68, 68, 0.3)",
                    "rgba(79, 70, 229, 0.35)", "rgba(239, 68, 68, 0.25)",
                    "rgba(148, 163, 184, 0.3)", "rgba(239, 68, 68, 0.35)",
                    "rgba(6, 182, 212, 0.35)", "rgba(239, 68, 68, 0.25)",
                    "rgba(236, 72, 153, 0.3)", "rgba(239, 68, 68, 0.35)"
                ] if len(values) == 13 else ["rgba(16, 185, 129, 0.35)"] * len(values)
            )
        )])
        sankey_fig.update_layout(
            title= "Multi-Pathway Customer Journey Flow Diagram (Sankey)",
            height= 440
        )
        sankey_fig = apply_chart_theme(sankey_fig, height= 440)
        st.plotly_chart(sankey_fig, use_container_width= True)

        prom_pct = (nps_prom_r / (nps_prom_r + nps_prom_nr) * 100) if (nps_prom_r + nps_prom_nr) > 0 else 100.0
        hi_fric_pct = (fric_hi_r / (fric_hi_r + fric_hi_nr) * 100) if (fric_hi_r + fric_hi_nr) > 0 else 0.0

        st.markdown(f"""
        <div class="takeaway-box">
            <div class="takeaway-title">Analytical Interpretation & Association Caveat</div>
            The multi-pathway flow illustrates strong empirical associations across the customer cohort: 
            <b>{prom_pct:.1f}% of recorded NPS Promoters ({nps_prom_r + nps_prom_nr} customers)</b> converted into campaign responders, while 
            customers experiencing service friction (<b>≥2 complaints:</b> {fric_hi_r + fric_hi_nr:,} customers, {hi_fric_pct:.1f}% response rate) show substantial attrition into non-responders. 
            However, as emphasised throughout our Phase 2 exploratory findings, these describe <b>associations in the dataset</b>; 
            they do not prove that complaints alone caused non-response without accounting for overall customer engagement, spend, and ordering cadence.
        </div>
        """, unsafe_allow_html= True)

    st.markdown("---")

    # 3. Interconnection Matrix (Heatmap)
    st.subheader("2. Correlation & Interrelationship Matrix (All Predictors + Target)")
    st.write(
        "Examining pairwise linear correlations reveals both direct relationships with the campaign response target "
        "and tight collinearity clusters among transactional predictors:"
    )

    if not m_camp.empty:
        corr_cols = [
            "Customer_Sales", "Unique_Products", "Number_Invoices",
            "nps", "n_comp", "n_communications", "loyalty", "response"
        ]
        available_corr = [c for c in corr_cols if c in m_camp.columns]
        corr_df = m_camp[available_corr].corr().round(3)

        fig_corr = px.imshow(
            corr_df,
            text_auto= True,
            aspect= "auto",
            color_continuous_scale= CHART_PALETTE["diverging_rdbu"],
            zmin= -0.7,
            zmax= 0.7,
            title= "Pairwise Correlation Matrix (Pearson r: Independent Predictors & Target Response)",
            labels= dict(color= "Correlation (r)")
        )
        fig_corr = apply_chart_theme(fig_corr, height= 480)
        st.plotly_chart(fig_corr, use_container_width= True)

        # Dynamic correlation metrics
        r_prod_sales = corr_df.loc["Unique_Products", "Customer_Sales"] if ("Unique_Products" in corr_df.index and "Customer_Sales" in corr_df.columns) else 0.655
        r_inv_prod = corr_df.loc["Number_Invoices", "Unique_Products"] if ("Number_Invoices" in corr_df.index and "Unique_Products" in corr_df.columns) else 0.640
        r_inv_sales = corr_df.loc["Number_Invoices", "Customer_Sales"] if ("Number_Invoices" in corr_df.index and "Customer_Sales" in corr_df.columns) else 0.548

        r_nps_resp = corr_df.loc["nps", "response"] if ("nps" in corr_df.index and "response" in corr_df.columns) else 0.227
        r_loy_resp = corr_df.loc["loyalty", "response"] if ("loyalty" in corr_df.index and "response" in corr_df.columns) else 0.154
        r_comm_resp = corr_df.loc["n_communications", "response"] if ("n_communications" in corr_df.index and "response" in corr_df.columns) else 0.125
        r_comp_resp = corr_df.loc["n_comp", "response"] if ("n_comp" in corr_df.index and "response" in corr_df.columns) else -0.060

        col_c_text1, col_c_text2 = st.columns(2)
        with col_c_text1:
            st.info(f"""
            **Transactional Collinearity Cluster:**
            - `Unique_Products` ↔ `Customer_Sales`: **r = {r_prod_sales:+.3f}**
            - `Number_Invoices` ↔ `Unique_Products`: **r = {r_inv_prod:+.3f}**
            - `Number_Invoices` ↔ `Customer_Sales`: **r = {r_inv_sales:+.3f}**
            
            *These three transactional features form a tightly coupled behavioral group, requiring **multivariable modeling** to isolate their distinct contributions.*
            """)
        with col_c_text2:
            st.info(f"""
            **Bivariate Target Relationships (`response`):**
            - `nps` ↔ `response`: **r = {r_nps_resp:+.3f}** (Strongest single linear association)
            - `loyalty` ↔ `response`: **r = {r_loy_resp:+.3f}** (Positive affinity association)
            - `n_communications` ↔ `response`: **r = {r_comm_resp:+.3f}** (Positive touchpoint association)
            - `n_comp` ↔ `response`: **r = {r_comp_resp:+.3f}** (Negative operational friction drag)
            """)

    st.markdown("---")

    # 4. Multi-Variable Dynamic Interconnection Sandbox
    st.subheader("3. Dynamic Bivariate Interconnection Explorer")
    st.write(
        "Select any two independent predictors to plot on the X and Y axes, size points by a third predictor, "
        "and inspect how campaign response ($0$ vs $1$) separates across the empirical customer landscape:"
    )

    if not m_camp.empty:
        m_sample = m_camp.sample(n= min(1200, len(m_camp)), random_state= 42).copy()
        m_sample["Response_Outcome"] = m_sample["response"].map({0: "No Response (0)", 1: "Responded (1)"})

        col_sel1, col_sel2, col_sel3 = st.columns(3)
        with col_sel1:
            x_axis_var = st.selectbox("X-Axis Independent Variable:", expected_predictors, index= 3)
        with col_sel2:
            y_axis_var = st.selectbox("Y-Axis Independent Variable:", expected_predictors, index= 0)
        with col_sel3:
            size_var = st.selectbox("Bubble Size Independent Variable:", expected_predictors, index= 1)

        # Plotly size parameter strictly requires non-negative values (clips returns/refunds)
        m_sample["_scaled_size"] = m_sample[size_var].clip(lower= 0.1)

        fig_dynamic_scatter = px.scatter(
            m_sample,
            x= x_axis_var,
            y= y_axis_var,
            size= "_scaled_size",
            color= "Response_Outcome",
            color_discrete_map= {
                "Responded (1)": CHART_PALETTE["success"],
                "No Response (0)": CHART_PALETTE["danger"]
            },
            opacity= 0.7,
            title= f"Customer Landscape: {x_axis_var} vs {y_axis_var} (Sized by {size_var})",
            labels= {"Response_Outcome": "Campaign Response (Y)", "_scaled_size": size_var},
            hover_data= {x_axis_var: True, y_axis_var: True, size_var: True, "_scaled_size": False}
        )
        fig_dynamic_scatter = apply_chart_theme(fig_dynamic_scatter, height= 450)
        st.plotly_chart(fig_dynamic_scatter, use_container_width= True)