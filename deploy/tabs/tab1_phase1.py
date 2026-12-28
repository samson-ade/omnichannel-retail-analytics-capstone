"""Tab 1: Phase 1 — Data Management, Quality Audit, Temporal Series & 9 Core Functions."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import streamlit as st
from .styles import CHART_PALETTE, apply_chart_theme


def render_tab1_phase1(p1_data):
    """Render the Phase 1 Data Management & Temporal Seasonality tab."""
    st.markdown("""
    <div class="ui-card">
        <div class="ui-card-header">
            <span>Stage 1: Data Management, Quality Audit, Time Series & 9 Core Functions</span>
        </div>
        <div class="ui-card-sub">
            Ingestion of 330k+ raw UK transactions and Jan 2024 campaign data, data hygiene audit, 
            time-of-day/weekly/monthly temporal decomposition, and systematic engineering of the 9 core functions and features.
        </div>
    </div>
    """, unsafe_allow_html= True)

    # ==========================================================================
    # SECTION 1: THE 9 CORE FUNCTIONS & FEATURES FRAMEWORK
    # ==========================================================================
    st.subheader("1. The 9 Core Analytical Functions & Features Framework")
    st.write(
        "Phase 1 systematically processes raw transaction lines into two complementary analytic tiers: "
        "**Features 1–5** (Customer-level behavioral aggregations for campaign modeling) and "
        "**Functions 6–9** (Temporal time series decompositions across year, month, weekday, and intraday hour):"
    )

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        st.markdown("""
        **Tier 1: Customer Behavioral Profiling (Features 1–5)**
        - **Feature 1 (`Customer_Sales`):** Net monetary expenditure per customer (€), accounting for refunds and cancellations.
        - **Feature 2 (`Unique_Products`):** Catalog breadth and product variety purchased across all shopping visits.
        - **Feature 3 (`Number_Invoices` & `Number_Days_Purchased`):** Total ordering frequency and discrete purchasing days.
        - **Feature 4 (`Avg_Basket_Value` & `Total_Quantity_Purchased`):** Invoice-level spending density and physical unit volume.
        - **Feature 5 (`Avg_Quantity_Per_Purchase`):** Item-level basket depth indicating B2B wholesale vs B2C retail behavior.
        """)

    with f_col2:
        st.markdown("""
        **Tier 2: Temporal & Trading Rhythms (Functions 6–9)**
        - **Function 6 (Intraday & Weekday Rhythm):** Sales and transaction frequency by day of week and 24-hour clock.
        - **Function 7 (Monthly & Annual Trajectory):** Month-by-month revenue seasonality and Q4 holiday surge.
        - **Function 8 (Basket & Transaction Density):** Average basket size (€) and transaction counts per calendar weekday.
        - **Function 9 (Peak Shopping Windows):** Tri-part intraday time-of-day segmentation (`Morning`, `Afternoon`, `Evening`).
        """)

    st.markdown("---")

    # ==========================================================================
    # SECTION 2: TIME-OF-DAY & INTRADAY HOURLY DYNAMICS (FUNCTIONS 6 & 9)
    # ==========================================================================
    st.subheader("2. Time of Day & Intraday Hourly Trading Rhythm (Functions 6 & 9)")
    tx_count = len(p1_data["rs_clean"]) if "rs_clean" in p1_data else 332664
    st.write(
        f"Decomposing {tx_count:,} transactions by hour of purchase and shopping window reveals exact operational windows "
        "when customer purchasing activity concentrates:"
    )

    tod_c1, tod_c2 = st.columns([1, 1])

    with tod_c1:
        # Function 6: Intraday Hourly Sales & Transactions
        if "hourly_summary" in p1_data:
            hr_dataset = p1_data["hourly_summary"].copy()
            fig_hr = make_subplots(specs= [[{"secondary_y": True}]])
            fig_hr.add_trace(
                go.Bar(
                    x= hr_dataset["Hour"],
                    y= hr_dataset["Sales"],
                    name= "Hourly Revenue (€)",
                    marker_color= CHART_PALETTE["primary"]
                ),
                secondary_y= False
            )
            fig_hr.add_trace(
                go.Scatter(
                    x= hr_dataset["Hour"],
                    y= hr_dataset["Transactions"],
                    name= "Transactions",
                    mode= "lines+markers",
                    line= dict(color= CHART_PALETTE["secondary"], width= 3)
                ),
                secondary_y=True
            )
            fig_hr.update_layout(
                title= "Hourly Sales & Transactions (Function 6)",
                xaxis= dict(title= "Hour of Day (24h Clock)", tickmode= "linear", dtick= 1),
                legend= dict(orientation= "h", yanchor= "bottom", y= 1.02, xanchor= "right", x= 1)
            )
            fig_hr.update_yaxes(title_text= "Sales (€)", secondary_y= False)
            fig_hr.update_yaxes(title_text= "Transaction Count", secondary_y= True)
            fig_hr = apply_chart_theme(fig_hr, height= 340)
            st.plotly_chart(fig_hr, use_container_width= True)

    with tod_c2:
        # Function 9: Peak Shopping Periods
        if "shopping_period_summary" in p1_data:
            sp_dataset = p1_data["shopping_period_summary"].copy()
            sp_dataset["Sales_Formatted"] = sp_dataset["Peak_Shopping_Period"].apply(lambda x: f"€{x:,.2f}")
            sp_dataset["Share_Pct"] = (sp_dataset["Peak_Shopping_Period"] / sp_dataset["Peak_Shopping_Period"].sum()) * 100

            fig_sp = px.pie(
                sp_dataset,
                names= "Day_Period",
                values= "Peak_Shopping_Period",
                hole= 0.65,
                title= "Revenue by Shopping Period (Function 9)",
                color= "Day_Period",
                color_discrete_map= CHART_PALETTE["shopping_period"]
            )
            fig_sp.update_traces(
                textinfo= "label+percent",
                hovertemplate= "<b>%{label}</b><br>Sales: €%{value:,.2f}<br>Share: %{percent}"
            )
            fig_sp = apply_chart_theme(fig_sp, height= 340, show_legend= True, is_pie= True)
            st.plotly_chart(fig_sp, use_container_width= True)

    # Intraday KPI Metric Callout
    tod_k1, tod_k2, tod_k3, tod_k4 = st.columns(4)

    # Dynamic metrics from Function 6 and Function 9 summaries
    morn_val, morn_share = 2292071.29, 36.6
    aft_val, aft_share = 3828833.21, 61.1
    eve_val, eve_share = 144091.18, 2.3
    peak_hr, peak_rev, peak_tx = 12, 1045896.12, 3048

    if "shopping_period_summary" in p1_data:
        sp_calc = p1_data["shopping_period_summary"].set_index("Day_Period")["Peak_Shopping_Period"]
        tot_sp = sp_calc.sum()
        if tot_sp > 0:
            morn_val = sp_calc.get("Morning", morn_val)
            aft_val = sp_calc.get("Afternoon", aft_val)
            eve_val = sp_calc.get("Evening", eve_val)
            morn_share = (morn_val / tot_sp) * 100
            aft_share = (aft_val / tot_sp) * 100
            eve_share = (eve_val / tot_sp) * 100

    if "hourly_summary" in p1_data:
        hr_df = p1_data["hourly_summary"]
        if "Sales" in hr_df.columns:
            peak_row = hr_df.loc[hr_df["Sales"].idxmax()]
            peak_hr = int(peak_row["Hour"])
            peak_rev = float(peak_row["Sales"])
            peak_tx = int(peak_row["Transactions"]) if "Transactions" in peak_row else 3048

    tod_k1.metric("Morning Sales (<12h)", f"€{morn_val:,.0f}", f"{morn_share:.1f}% of Annual Revenue")
    tod_k2.metric("Peak Hour of the Day", f"{peak_hr}:00 Midday", f"€{peak_rev:,.0f} ({peak_tx:,} Invoices)")
    tod_k3.metric("Afternoon Sales (12–18h)", f"€{aft_val:,.0f}", f"{aft_share:.1f}% of Annual Revenue")
    tod_k4.metric("Evening Sales (≥18h)", f"€{eve_val:,.0f}", f"{eve_share:.1f}% of Annual Revenue")

    gw_pct = 56.5
    gw_sales = 3542003.90
    if "hourly_summary" in p1_data:
        hr_df = p1_data["hourly_summary"]
        if "Sales" in hr_df.columns and "Hour" in hr_df.columns:
            gw_sales = float(hr_df[hr_df["Hour"].between(10, 13)]["Sales"].sum())
            tot_hr_sales = float(hr_df["Sales"].sum())
            if tot_hr_sales > 0:
                gw_pct = (gw_sales / tot_hr_sales) * 100

    st.markdown(f"""
    <div class= "time-of-day-box">
        <div class= "time-of-day-title">Operational Time-of-Day Insights</div>
        <ul>
            <li><b>The 10:00 AM – 2:00 PM Golden Window:</b> Customer transactions accelerate dramatically starting at 9:00 AM, peaking at {peak_hr}:00 PM midday (€{peak_rev/1e6:.2f}M across {peak_tx:,} invoices), and remaining strong through 2:00 PM. Over <b>{gw_pct:.1f}% of total annual sales</b> (€{gw_sales/1e6:.2f}M) occur within this 4-hour window.</li>
            <li><b>Commercial Significance:</b> This daytime concentration reflects business procurement hours and lunch-break retail orders. Evening revenue contributes only {eve_share:.1f}%, demonstrating that email marketing campaigns should be deployed between <b>9:30 AM and 11:30 AM</b> to maximise immediate open-and-convert rates.</li>
        </ul>
    </div>
    """, unsafe_allow_html= True)

    st.markdown("---")

    # ==========================================================================
    # SECTION 3: WEEKDAY & MONTHLY TRADING RHYTHMS (FUNCTIONS 7 & 8)
    # ==========================================================================
    st.subheader("3. Weekday & Month-on-Month Trading Dynamics (Functions 7 & 8)")
    f1_c1, f1_c2 = st.columns(2)

    with f1_c1:
        if "day_summary" in p1_data:
            day_dataset = p1_data["day_summary"].copy()
            fig_day = make_subplots(specs= [[{"secondary_y": True}]])
            fig_day.add_trace(
                go.Bar(
                    x= day_dataset["Day_Name"],
                    y= day_dataset["Sales_Per_Day"],
                    name= "Sales Revenue (€)",
                    marker_color= CHART_PALETTE["primary"]
                ),
                secondary_y=False
            )
            fig_day.add_trace(
                go.Scatter(
                    x= day_dataset["Day_Name"],
                    y= day_dataset["Transaction_Day"],
                    name= "Transactions",
                    mode= "lines+markers",
                    line= dict(color= CHART_PALETTE["secondary"], width= 3)
                ),
                secondary_y= True
            )
            fig_day.update_layout(
                title="Sales & Transactions by Day of the Week (Functions 6 & 8)",
                legend= dict(orientation= "h", yanchor= "bottom", y= 1.02, xanchor= "right", x= 1)
            )
            fig_day.update_yaxes(title_text= "Sales (€)", secondary_y= False)
            fig_day.update_yaxes(title_text= "Transaction Count", secondary_y= True)
            fig_day = apply_chart_theme(fig_day, height= 350)
            st.plotly_chart(fig_day, use_container_width= True)

    with f1_c2:
        if "monthly_summary" in p1_data:
            month_dataset = p1_data["monthly_summary"].copy()
            fig_month = px.bar(
                month_dataset,
                x= "Month_Name",
                y= "Sales_Per_Month",
                title= "Monthly Revenue Trajectory (Function 7: Q4 Surge)",
                labels= {"Month_Name": "Month", "Sales_Per_Month": "Revenue (€)"},
                color= "Sales_Per_Month",
                color_continuous_scale= CHART_PALETTE["sequential_indigo"]
            )
            fig_month = apply_chart_theme(fig_month, height= 350, show_legend= False)
            st.plotly_chart(fig_month, use_container_width= True)

    st.markdown("---")

    # ==========================================================================
    # SECTION 4: ENGINEERED CUSTOMER BEHAVIORAL PROFILES (FEATURES 1–5)
    # ==========================================================================
    st.subheader("5. Engineered Customer Behavioral Profiles (Features 1–5)")
    st.write("Select an engineered customer-level behavioral feature to inspect its empirical distribution and summary statistics:")

    feat_options = [
        "Customer_Sales",
        "Unique_Products",
        "Number_Invoices",
        "Avg_Basket_Value",
        "Total_Quantity_Purchased",
        "Number_Days_Purchased"
    ]
    
    # Filter available features in master campaign data
    available_feats = feat_options
    if "master_campaign" in p1_data:
        available_feats = [col for col in feat_options if col in p1_data["master_campaign"].columns]

    feat_picker = st.selectbox(
        "Select engineered customer feature:",
        available_feats,
        index= 0
    )

    if "master_campaign" in p1_data and feat_picker in p1_data["master_campaign"].columns:
        m_camp = p1_data["master_campaign"]
        s_feat = m_camp[feat_picker].dropna()

        f_m1, f_m2, f_m3, f_m4 = st.columns(4)
        f_m1.metric("Mean", f"{s_feat.mean():,.2f}")
        f_m2.metric("Median (P50)", f"{s_feat.median():,.2f}")
        f_m3.metric("Standard Deviation", f"{s_feat.std():,.2f}")
        f_m4.metric("Maximum Observed", f"{s_feat.max():,.2f}")

        fig_dist = px.histogram(
            m_camp,
            x= feat_picker,
            marginal= "box",
            nbins= 40,
            title= f"Empirical Distribution of {feat_picker} across Customer Cohort",
            color_discrete_sequence= [CHART_PALETTE["primary"]]
        )
        fig_dist = apply_chart_theme(fig_dist, height= 380)
        st.plotly_chart(fig_dist, use_container_width= True)
