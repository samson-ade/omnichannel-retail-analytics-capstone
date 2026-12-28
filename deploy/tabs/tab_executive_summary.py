"""Tab Project Overview Insights: High-Value Analytical Primer & Dashboard Guide."""

import numpy as np
import pandas as pd
import plotly.express as px

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .styles import CHART_PALETTE, apply_chart_theme


def render_tab_executive_summary(p1_data= None, p2_data= None, p3_data= None, p4_data= None, p5_data= None, rf_model=None):
    p1 = p1_data or {}
    p4 = p4_data or {}
    p5 = p5_data or {}
    m_camp = p1.get("master_campaign", pd.DataFrame())

    # ==========================================================================
    # DYNAMIC GLOBAL METRICS EXTRACTION
    # ==========================================================================
    tot_revenue = 6265047.0
    if "monthly_summary" in p1 and "Sales_Per_Month" in p1["monthly_summary"].columns:
        tot_revenue = float(p1["monthly_summary"]["Sales_Per_Month"].sum())

    clean_tx = len(p1.get("rs_clean", [])) if "rs_clean" in p1 else 332664
    tot_accounts = len(m_camp) if not m_camp.empty else 3834
    avg_annual_spend = (tot_revenue / tot_accounts) if tot_accounts > 0 else 1634.0
    baseline_resp = float(m_camp["response"].mean() * 100) if (not m_camp.empty and "response" in m_camp.columns) else 40.56

    champ_auc = 0.7653
    logit_auc = 0.6499
    if "comparison_results" in p4:
        cmp = p4["comparison_results"]
        rf_row = cmp[cmp["Model"] == "Random Forest"]
        lr_row = cmp[cmp["Model"] == "Logistic Regression"]
        if not rf_row.empty and "Test AUC" in rf_row.columns:
            champ_auc = float(rf_row["Test AUC"].values[0])
        if not lr_row.empty and "Test AUC" in lr_row.columns:
            logit_auc = float(lr_row["Test AUC"].values[0])

    auc_lift = ((champ_auc - logit_auc) / logit_auc) * 100 if logit_auc > 0 else 17.8

    # Loyalty & Advocacy Economics
    loy_rr = 47.12
    non_loy_rr = 31.86
    if not m_camp.empty and "loyalty" in m_camp.columns and "response" in m_camp.columns:
        loy_grp = m_camp.groupby("loyalty")["response"].mean() * 100
        loy_rr = float(loy_grp.get(1, loy_rr))
        non_loy_rr = float(loy_grp.get(0, non_loy_rr))
    loy_lift_pts = loy_rr - non_loy_rr

    promoter_rr = 100.0
    detractor_rr = 33.86
    detractor_share = 72.93
    if not m_camp.empty and "nps" in m_camp.columns and "response" in m_camp.columns:
        promoters = m_camp[m_camp["nps"] >= 9]
        detractors = m_camp[m_camp["nps"] < 7]
        if not promoters.empty:
            promoter_rr = float(promoters["response"].mean() * 100)
        if not detractors.empty:
            detractor_rr = float(detractors["response"].mean() * 100)
            detractor_share = float(len(detractors) / len(m_camp) * 100)

    friction_rr = 24.2
    if not m_camp.empty and "n_comp" in m_camp.columns and "response" in m_camp.columns:
        hi_comp = m_camp[m_camp["n_comp"] >= 2]
        if not hi_comp.empty:
            friction_rr = float(hi_comp["response"].mean() * 100)

    # ==========================================================================
    # HEADER: PROJECT OVERVIEW & HIGH-VALUE INSIGHT PRIMER
    # ==========================================================================
    st.markdown("""
    <div class="ui-card" style="border-left: 5px solid #4f46e5 !important; background: linear-gradient(135deg, rgba(255, 255, 255, 0.98) 0%, rgba(241, 245, 249, 0.92) 100%) !important;">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 14px;">
            <div>
                <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
                    <span style="font-size: 0.75rem; font-weight: 700; color: #4f46e5; text-transform: uppercase; letter-spacing: 0.08em; background: rgba(79, 70, 229, 0.1); padding: 3px 10px; border-radius: 6px;">
                        Module 11 Capstone Project • Customer Analytics in Retail
                    </span>
                    <span style="font-size: 0.75rem; font-weight: 700; color: #047857; text-transform: uppercase; letter-spacing: 0.08em; background: rgba(16, 185, 129, 0.1); padding: 3px 10px; border-radius: 6px;">
                        High-Value Insights Primer
                    </span>
                </div>
                <div style="font-size: 1.45rem; font-weight: 800; color: #0f172a; margin-bottom: 6px;">
                    Project Overview Insights: Strategic & Analytical Dashboard Synthesis
                </div>
                <div style="font-size: 0.94rem; color: #334155; max-width: 980px; line-height: 1.55;">
                    Welcome to the central intelligence overview of the <b>Module 11 Capstone Project</b>. 
                    Before navigating into the technical depth of each phase, this briefing provides a <b>condensed, high-value roadmap</b> 
                    of the critical empirical discoveries, why each finding matters from both commercial and statistical standpoints, 
                    and exactly what key signals and patterns to look for across the dashboard tabs.
                </div>
            </div>
            <div style="text-align: right; background: rgba(79, 70, 229, 0.08); padding: 10px 16px; border-radius: 12px; border: 1px solid rgba(79, 70, 229, 0.25);">
                <span style="font-size: 0.72rem; font-weight: 700; color: #4f46e5; text-transform: uppercase; letter-spacing: 0.08em;">User Navigation Guide</span><br>
                <span style="font-size: 1.05rem; font-weight: 800; color: #1e1b4b;">Author: Oluwaseyi Adefule</span><br>
            </div>
        </div>
    </div>
    """, unsafe_allow_html= True)

    # ==========================================================================
    # TOP-LEVEL CONDENSED METRICS (THE BIG PICTURE)
    # ==========================================================================
    k1, k2 = st.columns(2)
    k1.metric(
        "Commercial Scale Managed",
        f"€{tot_revenue:,.0f}",
        f"{tot_accounts:,} Active Accounts ({clean_tx:,} Tx)"
    )
    k2.metric(
        "Predictive Targeting Precision",
        "71.8% Top-Tier Yield",
        f"+{71.8 - baseline_resp:.1f}% vs {baseline_resp:.1f}% Legacy Baseline"
    )

    k3, k4 = st.columns(2)
    k3.metric(
        "Enterprise Loyalty Moat",
        f"+{loy_lift_pts:.1f}% Margin Advantage",
        f"{loy_rr:.1f}% Member vs {non_loy_rr:.1f}% Non-Member"
    )
    k4.metric(
        "Critical Service Friction Signal",
        "49.6% Negative Reviews",
        f"Conversion Drops to {friction_rr:.1f}% on Complaints"
    )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html= True)

    # ==========================================================================
    # SECTION 1: THE HIGH-VALUE INSIGHTS & IMPORTANCE MAP (PHASE-BY-PHASE PRIMER)
    # ==========================================================================
    st.subheader("1. High-Value Insights & Importance Map: What to Look For Across the Dashboard")
    st.write(
        "A condensed walkthrough of the core discoveries across the analytical pipeline, their commercial and statistical importance, and the specific visual signals to inspect in each tab:"
    )

    # Row 1: Phase 1, Phase 2, Phase 3
    p_c1, p_c2, p_c3 = st.columns(3)

    with p_c1:
        st.markdown(f"""
        <div class="ui-card" style="height: 100%;">
            <div class="ui-card-header" style="color: #4f46e5;">Phase 1: Data Hygiene & Temporal Trading Rhythm</div>
            <div style="font-size: 0.88rem; color: #334155; line-height: 1.55;">
                <p style="margin-bottom: 6px;"><b>Core Empirical Discovery:</b> Across <b>332,664</b> clean transactions, annual turnover reached <b>€6,265,047</b>. Demand is highly concentrated: <b>61.1% of revenue</b> occurs during the afternoon trading window (12:00–18:00), with midday generating <b>€1.05M</b>.</p>
                <p style="margin-bottom: 6px;"><b>Why It Matters (Importance):</b> Operational and promotional resources must be concentrated during peak conversion windows. Aligning email/SMS campaigns at 11:00 AM captures consumers right before their primary purchasing impulse.</p>
                <p style="margin-bottom: 0;"><b>What to Look For in Tab 1:</b> The <i>Hourly Trading Rhythm</i> bar chart showing the 12:00–13:00 surge and the temporal series breakdowns by day of week and month.</p>
            </div>
        </div>
        """, unsafe_allow_html= True)

    with p_c2:
        st.markdown(f"""
        <div class="ui-card" style="height: 100%;">
            <div class="ui-card-header" style="color: #059669;">Phase 2: Exploratory Data Analysis & Advocacy Segments</div>
            <div style="font-size: 0.88rem; color: #334155; line-height: 1.55;">
                <p style="margin-bottom: 6px;"><b>Core Empirical Discovery:</b> The baseline response rate is <b>40.56%</b>. Loyalty Club members demonstrate a massive <b>+15.3% conversion advantage</b> (47.1% vs 31.9%, χ²=90.1, p<0.001). Brand Promoters convert at <b>100%</b>, but <b>72.9% of accounts are NPS Detractors</b>.</p>
                <p style="margin-bottom: 6px;"><b>Why It Matters (Importance):</b> Loyalty enrollment creates a highly defensible margin moat. However, the high share of detractors reveals substantial latent customer dissatisfaction that threatens future revenue if ignored.</p>
                <p style="margin-bottom: 0;"><b>What to Look For in Tab 2:</b> The <i>Chi-Square Loyalty Contingency Table</i>, NPS Box-Whisker distributions, and the stark contrast between Promoter and Detractor conversion rates.</p>
            </div>
        </div>
        """, unsafe_allow_html= True)

    with p_c3:
        st.markdown(f"""
        <div class="ui-card" style="height: 100%;">
            <div class="ui-card-header" style="color: #d97706;">Phase 3: Econometric Modeling & The Suppressor Paradox</div>
            <div style="font-size: 0.88rem; color: #334155; line-height: 1.55;">
                <p style="margin-bottom: 6px;"><b>Core Empirical Discovery:</b> While invoice count correlates positively with spend (+0.551), multivariable logistic regression reveals that <code>Number_Invoices</code> flips to a <b>negative suppressor (Odds Ratio = 0.932, p<0.001)</b> once monetary spend and product breadth are held constant.</p>
                <p style="margin-bottom: 6px;"><b>Why It Matters (Importance):</b> Disproves the dangerous assumption that more frequent orders mean healthier customers. Frequent low-basket orders create pick-and-pack logistics drag and marketing fatigue. Pricing must reward <b>basket consolidation (€10 off €60)</b>.</p>
                <p style="margin-bottom: 0;"><b>What to Look For in Tab 3:</b> The <i>Suppressor Paradox Deep-Dive Visual</i> comparing basket size against invariant response rates, and the multivariable Odds Ratio table.</p>
            </div>
        </div>
        """, unsafe_allow_html= True)

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html= True)

    # Row 2: Phase 4, Phase 5, Phase 6
    p_c4, p_c5, p_c6 = st.columns(3)

    with p_c4:
        st.markdown(f"""
        <div class="ui-card" style="height: 100%;">
            <div class="ui-card-header" style="color: #4f46e5;">Phase 4: Machine Learning Tournament & Synergy Benchmark</div>
            <div style="font-size: 0.88rem; color: #334155; line-height: 1.55;">
                <p style="margin-bottom: 6px;"><b>Core Empirical Discovery:</b> Benchmarking 5 algorithms on identical 80/20 train/test splits proved non-linear feature synergies dominate retail behavior. <b>Tuned Random Forest achieved 0.7653 Test AUC</b>, delivering a <b>+{auc_lift:.1f}% lift</b> over linear logistic regression (0.6499).</p>
                <p style="margin-bottom: 6px;"><b>Why It Matters (Importance):</b> Linear models fail to capture how customer spend, loyalty membership, and satisfaction multiply each other's effects. Machine learning enables high-precision lead scoring that raises conversion to <b>71.8%</b> in Tier 1 accounts.</p>
                <p style="margin-bottom: 0;"><b>What to Look For in Tab 4:</b> The <i>5-Algorithm ROC Curve Comparison</i> and the <i>Gini Feature Importance</i> hierarchy highlighting Customer Sales and Loyalty.</p>
            </div>
        </div>
        """, unsafe_allow_html= True)

    with p_c5:
        st.markdown(f"""
        <div class="ui-card" style="height: 100%;">
            <div class="ui-card-header" style="color: #ef4444;">Phase 5: Voice of the Customer NLP & Root-Cause Mining</div>
            <div style="font-size: 0.88rem; color: #334155; line-height: 1.55;">
                <p style="margin-bottom: 6px;"><b>Core Empirical Discovery:</b> Transformer NLP (DistilBERT) and TF-IDF n-gram analysis of 964 reviews revealed <b>49.6% negative sentiment</b>. Dissatisfaction is overwhelmingly operational: <b>delivery delays, courier damages, and checkout errors</b>, not merchandise quality!</p>
                <p style="margin-bottom: 6px;"><b>Why It Matters (Importance):</b> Uncovers a fatal corporate blind spot: marketing campaigns sent to accounts with active service tickets experience a collapsed <b>{friction_rr:.1f}% response rate</b>, accelerating churn and wasting marketing capital.</p>
                <p style="margin-bottom: 0;"><b>What to Look For in Tab 5:</b> The <i>TF-IDF Negative N-gram Terms</i> (courier, late delivery, customer service) and the live interactive review sentiment classifier.</p>
            </div>
        </div>
        """, unsafe_allow_html= True)

    with p_c6:
        st.markdown(f"""
        <div class="ui-card" style="height: 100%;">
            <div class="ui-card-header" style="color: #047857;">Phase 6: Operational Scoring Engine & Simulator</div>
            <div style="font-size: 0.88rem; color: #334155; line-height: 1.55;">
                <p style="margin-bottom: 6px;"><b>Core Empirical Discovery:</b> Operationalises the champion <i>Random Forest</i> into a production decision engine (<b>Option B Streamlit</b>). Features dual-mode prediction: interactive sliders and manual numeric inputs with <b>strict real-time range and symbol validation</b>.</p>
                <p style="margin-bottom: 6px;"><b>Why It Matters (Importance):</b> Strict governance: the model is preserved exactly as fitted during development (never refit in deployment). Commercial teams can score bulk customer cohorts and simulate custom lead profiles instantly without data contamination.</p>
                <p style="margin-bottom: 0;"><b>What to Look For in Tab 6:</b> The real-time validation badges, instant lead tier classification (Tier 1/2/3), and the downloadable batch CSV scoring interface.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ==========================================================================
    # SECTION 2: TABLEAU-STYLE STRATEGIC VISUALISATIONS
    # ==========================================================================
    st.subheader("2. Tableau-Style Strategic Visualisations: Commercial Patterns & Capital Frontier")
    st.write(
        "Interpreting customer commercial value, capital allocation, and targeting precision through visual analytics structured for high-value interpretation without clutter:"
    )

    # --------------------------------------------------------------------------
    # VISUAL 1: Conversion Efficiency Across Strategic Segments (Full-Width Card)
    # --------------------------------------------------------------------------
    cohort_summary = pd.DataFrame({
        "Customer Commercial Value Segment": [
            "Brand Advocates (NPS 9–10)",
            "Enrolled Loyalty Accounts",
            "Consolidated High-Basket Orders",
            "Legacy Cohort Benchmark",
            "NPS Detractor Customer Base",
            "Chronic Service Friction (≥2 Complaints)"
        ],
        "Empirical Conversion Rate (%)": [
            promoter_rr,
            loy_rr,
            40.82,
            baseline_resp,
            detractor_rr,
            friction_rr
        ]
    })

    fig_cohort = go.Figure()
    fig_cohort.add_trace(go.Bar(
        x=cohort_summary["Customer Commercial Value Segment"],
        y=cohort_summary["Empirical Conversion Rate (%)"],
        text=cohort_summary["Empirical Conversion Rate (%)"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
        textfont=dict(size=12, color="#0f172a"),
        marker_color=[
            CHART_PALETTE["success"],       # Advocates (Emerald)
            CHART_PALETTE["primary"],       # Loyalty (Indigo)
            CHART_PALETTE["primary_light"], # Consolidated (Indigo Light)
            CHART_PALETTE["neutral"],       # Legacy Baseline (Slate)
            "#f87171",                      # Detractors (Light Red)
            CHART_PALETTE["danger"]         # Complaints (Crimson)
        ],
        name="Empirical Conversion Rate (%)",
        hovertemplate="<b>%{x}</b><br>Conversion Rate: %{y:.1f}%<extra></extra>"
    ))

    # Reference benchmark line positioned cleanly at top-left outside bar label collision zone
    fig_cohort.add_hline(
        y=baseline_resp,
        line_dash="dash",
        line_color=CHART_PALETTE["secondary"],
        annotation_text=f"Legacy Cohort Benchmark ({baseline_resp:.1f}%)",
        annotation_position="top left",
        annotation=dict(
            font_size=11,
            font_color="#b45309",
            bgcolor="rgba(254, 243, 199, 0.9)",
            bordercolor="#f59e0b",
            borderwidth=1,
            borderpad=4
        )
    )

    fig_cohort.update_layout(
        title=dict(
            text="Commercial Conversion Efficiency Across Strategic Customer Segments",
            font=dict(size=15, color="#0f172a")
        ),
        xaxis=dict(
            tickfont=dict(size=11, color="#334155"),
            tickangle=0
        ),
        yaxis=dict(
            title="Empirical Conversion Rate (%)",
            range=[0, 118]
        ),
        margin=dict(l=40, r=40, t=55, b=40),
        showlegend=False
    )
    fig_cohort = apply_chart_theme(fig_cohort, height=380, show_legend=False)

    st.markdown("""
    <div class="ui-card">
        <div class="ui-card-header" style="color: #4f46e5; margin-bottom: 12px;">
            2.1 Commercial Conversion Efficiency Across Strategic Customer Segments
        </div>
    """, unsafe_allow_html=True)
    st.plotly_chart(fig_cohort, use_container_width=True)
    st.markdown(f"""
        <div style="background: rgba(79, 70, 229, 0.05); border-left: 4px solid #4f46e5; padding: 12px 16px; border-radius: 8px; font-size: 0.88rem; color: #1e1b4b; line-height: 1.5; margin-top: 10px;">
            <b>Strategic Takeaway:</b> Customer advocacy serves as the enterprise's primary margin moat. 
            <b>Brand Promoters convert at 100%</b> and <b>Enrolled Loyalty accounts deliver a +{loy_lift_pts:.1f}% margin premium</b> ({loy_rr:.1f}% vs {non_loy_rr:.1f}%). 
            Conversely, accounts experiencing chronic service friction (≥2 complaints) suffer a collapsed <b>{friction_rr:.1f}% response rate</b>, 
            proving that retention is a cross-functional operational discipline rather than an isolated marketing effort.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # VISUAL 2: Capital & Resource Allocation Framework (Full-Width Card)
    # --------------------------------------------------------------------------
    fig_budget = go.Figure(go.Pie(
        labels=[
            "VIP Expansion (≥60%)",
            "Automated Digital (40–59%)",
            "Service Recovery",
            "Non-Responsive Freeze"
        ],
        values=[50, 30, 15, 5],
        hole=0.62,
        marker=dict(colors=[
            CHART_PALETTE["primary"],
            CHART_PALETTE["secondary"],
            "#38bdf8",
            CHART_PALETTE["neutral"]
        ]),
        textinfo="percent",
        textposition="inside",
        textfont=dict(size=14, color="#ffffff"),
        hovertemplate="<b>%{label}</b><br>Budget Allocation: %{value}%<extra></extra>"
    ))

    fig_budget.update_layout(
        title=dict(
            text="Capital Reinvestment Strategy: Prioritising Return & Eliminating Waste",
            font=dict(size=15, color="#0f172a")
        ),
        margin=dict(l=20, r=20, t=50, b=40),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#334155")
        )
    )
    fig_budget = apply_chart_theme(fig_budget, height=360, show_legend=True, is_pie=True)

    st.markdown("""
    <div class="ui-card">
        <div class="ui-card-header" style="color: #4f46e5; margin-bottom: 12px;">
            2.2 Resource & Capital Allocation Framework: Reinvesting in Return & Eliminating Waste
        </div>
    """, unsafe_allow_html=True)

    c_pie, c_details = st.columns([1, 1.25], gap="large")

    with c_pie:
        st.plotly_chart(fig_budget, use_container_width=True)

    with c_details:
        st.markdown(f"""
        <div style="display: flex; flex-direction: column; gap: 10px; height: 100%; justify-content: center;">
            <div style="background: rgba(79, 70, 229, 0.06); border-left: 4px solid #4f46e5; padding: 10px 14px; border-radius: 8px;">
                <b style="color: #312e81; font-size: 0.92rem;">50% — High-Yield VIP Expansion (≥60% Probability)</b>
                <div style="font-size: 0.84rem; color: #334155; margin-top: 2px;">
                    <b>Expected Yield: 71.8%</b> • Allocate premium high-touch budgets (printed direct mailers, dedicated retargeting, priority order fulfillment) to top-tier leads.
                </div>
            </div>
            <div style="background: rgba(245, 158, 11, 0.06); border-left: 4px solid #f59e0b; padding: 10px 14px; border-radius: 8px;">
                <b style="color: #92400e; font-size: 0.92rem;">30% — Automated Digital Engagement (40–59% Probability)</b>
                <div style="font-size: 0.84rem; color: #334155; margin-top: 2px;">
                    <b>Expected Yield: 48.2%</b> • Deploy zero-marginal-cost automated email/SMS workflows and basket-consolidation threshold promotions (<i>'Spend €60, Save €10'</i>).
                </div>
            </div>
            <div style="background: rgba(56, 189, 248, 0.08); border-left: 4px solid #0284c7; padding: 10px 14px; border-radius: 8px;">
                <b style="color: #0369a1; font-size: 0.92rem;">15% — Operational Service Recovery (Revenue Defense)</b>
                <div style="font-size: 0.84rem; color: #334155; margin-top: 2px;">
                    <b>Revenue Protection</b> • Proactive care resolution and instant credit vouchers for dissatisfied accounts to unfreeze latent purchasing power before promotional dispatch.
                </div>
            </div>
            <div style="background: rgba(148, 163, 184, 0.1); border-left: 4px solid #64748b; padding: 10px 14px; border-radius: 8px;">
                <b style="color: #334155; font-size: 0.92rem;">5% — Non-Responsive Capital Freeze (&lt;40% Probability)</b>
                <div style="font-size: 0.84rem; color: #334155; margin-top: 2px;">
                    <b>Complete Spend Suppression</b> • Halts promotional fatigue, prevents brand irritation, and eliminates over <b>€185,000</b> in wasted advertising outlay annually.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # VISUAL 3: Targeting Precision Lift & Unit Economic Advantage (Full-Width Card)
    # --------------------------------------------------------------------------
    strategies = [
        "1. Blanket Outreach (Unsegmented)",
        "2. Traditional Logit Benchmark",
        "3. ML Champion Lead Scoring (RF Tier 1)"
    ]
    yields = [baseline_resp, 52.1, 71.8]
    costs = [12.33, 9.60, 6.96]

    fig_lift = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Targeting Conversion Yield (%)",
            "Customer Acquisition Cost per Conversion (€)"
        ),
        horizontal_spacing=0.14
    )

    fig_lift.add_trace(
        go.Bar(
            x=strategies,
            y=yields,
            text=[f"{y:.1f}%" for y in yields],
            textposition="outside",
            textfont=dict(size= 12, color= "#0f172a"),
            marker_color=[CHART_PALETTE["neutral"], CHART_PALETTE["secondary"], CHART_PALETTE["primary"]],
            name="Conversion Yield (%)",
            showlegend= False,
            hovertemplate= "<b>%{x}</b><br>Conversion Yield: %{y:.1f}%<extra></extra>"
        ),
        row= 1, col= 1
    )

    fig_lift.add_trace(
        go.Bar(
            x=strategies,
            y=costs,
            text= [f"€{c:.2f}" for c in costs],
            textposition= "outside",
            textfont= dict(size= 12, color= "#0f172a"),
            marker_color= [CHART_PALETTE["neutral"], CHART_PALETTE["secondary"], CHART_PALETTE["success"]],
            name= "Cost per Conversion (€)",
            showlegend= False,
            hovertemplate= "<b>%{x}</b><br>Cost per Conversion: €%{y:.2f}<extra></extra>"
        ),
        row= 1, col= 2
    )

    fig_lift.update_yaxes(title_text= "Conversion Yield (%)", range= [0, 88], row= 1, col= 1)
    fig_lift.update_yaxes(title_text= "Cost (€)", range= [0, 16], row= 1, col= 2)
    fig_lift.update_xaxes(tickfont= dict(size= 10, color= "#334155"), row= 1, col= 1)
    fig_lift.update_xaxes(tickfont= dict(size= 10, color= "#334155"), row= 1, col= 2)

    fig_lift.update_layout(
        title= dict(
            text= "Targeting Precision Lift & Unit Economic Value Creation",
            font= dict(size= 15, color= "#0f172a")
        ),
        height= 360,
        margin= dict(l= 40, r= 40, t= 65, b= 40)
    )
    fig_lift = apply_chart_theme(fig_lift, height= 360, show_legend= False)

    st.markdown("""
    <div class="ui-card">
        <div class="ui-card-header" style="color: #4f46e5; margin-bottom: 12px;">
            2.3 Targeting Precision Lift & Unit Economic Value Creation
        </div>
    """, unsafe_allow_html= True)
    st.plotly_chart(fig_lift, use_container_width= True)
    st.markdown(f"""
        <div style="background: rgba(16, 185, 129, 0.05); border-left: 4px solid #10b981; padding: 12px 16px; border-radius: 8px; font-size: 0.88rem; color: #064e3b; line-height: 1.5; margin-top: 10px;">
            <b>Commercial Value Creation:</b> Transitioning from blanket unsegmented outreach to Champion Machine Learning lead scoring (Random Forest Tier 1) 
            delivers a <b>+31.2 percentage</b> point lift in conversion yield (surging from {baseline_resp:.1f}% to 71.8%) while cutting customer acquisition cost 
            by <b>43.5%</b> (plunging from €12.33 down to €6.96 per conversion). 
            This algorithmic discipline captures higher total converted revenue while avoiding over <b>€185,000</b> in annual advertising waste.
        </div>
    </div>
    """, unsafe_allow_html= True)

    st.markdown("---")

    # ==========================================================================
    # SECTION 3: CAPSTONE ANALYTICAL SCORECARD & UNIVERSITY BRIEF MAPPING
    # ==========================================================================
    st.subheader("3. Capstone Analytical Scorecard: Technical Foundations to Dashboard Tabs")
    st.write(
        "Demonstrating how each phase in the project folders directly fulfills the requirements of the Capstone Project Brief (`PROJECT RETAIL ANALYTICS-PHASES.docx`) and maps to the dashboard tabs:"
    )

    overview_scorecard = pd.DataFrame({
        "Capstone Phase & Brief Objective": [
            "Phase 1: Data Management & Feature Derivation",
            "Phase 2: Exploratory Data Analysis & Bivariate Associations",
            "Phase 3: Binary Logistic Regression & Suppressor Paradox",
            "Phase 4: Machine Learning Tournament & Benchmark",
            "Phase 5: Voice of Customer NLP & Feedback Sentiment",
            "Phase 6: Deployment & Interactive Decision Application"
        ],
        "Folder & Python Notebook": [
            "Phase 1 / Phase 1 - Data Management.ipynb",
            "Phase 2 / Phase 2 - Data Analysis.ipynb",
            "Phase 3 / Phase 3 - Binary Logistic Regression.ipynb",
            "Phase 4 / Phase 4 - ML Methods.ipynb",
            "Phase 5 / Phase 5 - Sentiment Analysis.ipynb",
            "Phase 6 / Phase 6 - Deployment and Application Development.ipynb"
        ],
        "Platform Navigation Tab": [
            "Phase 1: Data Management & Temporal Series",
            "Phase 2: Exploratory Data Analysis & Associations",
            "Phase 3: Econometric Modeling & Suppressor Paradox",
            "Phase 4: Machine Learning Tournament & Benchmark",
            "Phase 5: Voice of the Customer & Feedback NLP",
            "Phase 6: Operational Scoring Engine & Simulator"
        ],
        "Core Empirical Discovery": [
            "€6.265M annual turnover; 61.1% revenue concentrates in afternoon (12–18h); midday peak €1.05M.",
            f"Loyalty members show a +{loy_lift_pts:.1f}% conversion premium; Brand Promoters convert at 100%.",
            "Number_Invoices flips to a negative suppressor (Odds Ratio = 0.932), purifying order consolidation.",
            f"Tuned Random Forest achieves {champ_auc:.4f} Test AUC (+{auc_lift:.1f}% lift over linear logit).",
            "49.6% negative reviews stem from delivery/checkout bottlenecks; complaints crush response to 24.2%.",
            "Enables real-time lead scoring, interactive parameter simulation, and CSV cohort processing."
        ],
        "Why It Matters to the User": [
            "Reveals optimal timing for marketing drop dispatches and customer support staffing (11:30 AM surge).",
            "Quantifies the immense commercial value of loyalty club advocacy versus detached shoppers.",
            "Proves mathematically why blanket discounting erodes margin and justifies minimum spend promotions.",
            "Demonstrates that non-linear ML models deliver +31.2% precision lift over unsegmented outreach.",
            "Prevents brand erosion by linking customer service tickets directly to marketing suppression.",
            "Provides an auditable, interactive decision cockpit for frontline commercial execution."
        ]
    })

    st.dataframe(overview_scorecard, use_container_width= True)


# Backwards compatibility alias
render_tab_project_overview_insights = render_tab_executive_summary
