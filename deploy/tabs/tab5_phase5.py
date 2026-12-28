"""Tab 5: Phase 5 — Voice of the Customer — NLP Sentiment & Thematic Extraction."""

import pandas as pd
import plotly.express as px
import streamlit as st

from .styles import CHART_PALETTE, apply_chart_theme


@st.cache_resource
def load_sentiment_pipeline():
    """Load DistilBERT sentiment analysis pipeline if transformers is installed."""
    try:
        from transformers import pipeline
        return pipeline(
            "sentiment-analysis",
            model= "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
            tokenizer= "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
        )
    except Exception:
        return None


def render_tab5_phase5(p5_data, sentiment_pipeline_loader=load_sentiment_pipeline, p1_data=None):
    """Render the Phase 5 Voice of Customer tab."""
    st.markdown("""
    <div class="ui-card">
        <div class="ui-card-header">
            <span>Stage 5: Voice of the Customer — NLP Sentiment & Thematic Extraction</span>
        </div>
        <div class="ui-card-sub">
            Natural language analysis of customer reviews using DistilBERT transformers, 
            connecting qualitative service bottlenecks directly to the quantitative NPS detractor finding in Phase 2.
        </div>
    </div>
    """, unsafe_allow_html= True)

    # ==========================================================================
    # SECTION 1: SENTIMENT SPLIT & CROSS-PHASE INTEGRATION
    # ==========================================================================
    tot_reviews = 964
    neg_reviews = 479
    neg_pct = 49.6
    if "sentiment_dist" in p5_data:
        s_dist = p5_data["sentiment_dist"]
        tot_reviews = int(s_dist["Review_Count"].sum())
        neg_row = s_dist[s_dist["sentiment"] == "Negative"]
        if not neg_row.empty:
            neg_reviews = int(neg_row["Review_Count"].values[0])
            neg_pct = float(neg_row["Percentage"].values[0])

    det_pct = 72.93
    hi_comp_rr = 24.2
    if p1_data and "master_campaign" in p1_data:
        m_camp = p1_data["master_campaign"]
        if "nps" in m_camp.columns:
            det_pct = float((m_camp["nps"] < 7).mean() * 100)
        if "n_comp" in m_camp.columns and "response" in m_camp.columns:
            hi_comp_rr = float(m_camp.loc[m_camp["n_comp"] >= 2, "response"].mean() * 100)

    st.subheader(f"1. Customer Sentiment Distribution (N = {tot_reviews:,} Written Reviews)")
    st.write(
        "Applying the multilingual DistilBERT transformer pipeline to classify unstructured customer text "
        "into positive, negative, and neutral categories:"
    )

    p5_c1, p5_c2 = st.columns(2)
    with p5_c1:
        if "sentiment_dist" in p5_data:
            s_dist = p5_data["sentiment_dist"]
            fig_p5_pie = px.pie(
                s_dist,
                names= "sentiment",
                values= "Review_Count",
                hole= 0.60,
                title= "Review Sentiment Breakdown (DistilBERT Classification)",
                color= "sentiment",
                color_discrete_map= CHART_PALETTE["sentiment"]
            )
            fig_p5_pie.update_traces(
                textinfo= "label+percent",
                hovertemplate= "<b>%{label}</b><br>Reviews: %{value}<br>Share: %{percent}"
            )
            fig_p5_pie = apply_chart_theme(fig_p5_pie, height= 340, is_pie= True)
            st.plotly_chart(fig_p5_pie, use_container_width= True)

    with p5_c2:
        st.markdown(f"""
        **Cross-Phase Integration & Qualitative Findings:**
        - **{neg_pct:.1f}% Negative Proportion ({neg_reviews:,} Reviews):** Closely mirrors our Phase 2 quantitative discovery that **{det_pct:.2f}%** of the customer cohort are NPS Detractors.
        - **Service Friction as Marketing Barrier:** The unstructured feedback demonstrates that dissatisfaction stems primarily from operational execution (delivery delays, checkout errors, billing discrepancies), not product quality.
        - **Direct Impact on Campaign Receptivity:** Disgruntled customers who register complaints (n_comp ≥ 2) exhibit campaign response rates of **{hi_comp_rr:.1f}%**, demonstrating that marketing outreach cannot succeed when divorced from customer support resolution.
        """)

    st.markdown("---")

    # ==========================================================================
    # SECTION 2: THEMATIC KEYWORD EXTRACTION (PAIN POINTS VS STRENGTHS)
    # ==========================================================================
    st.subheader("2. Extracted Thematic Terminology: Strengths vs Operational Pain Points")
    st.write(
        "Top lemmatised unigrams and bigrams extracted across positive and negative customer reviews:"
    )

    kw_c1, kw_c2 = st.columns(2)
    with kw_c1:
        if "positive_terms" in p5_data:
            pos_df = p5_data["positive_terms"].head(10).sort_values("Frequency", ascending= True)
            fig_pos_terms = px.bar(
                pos_df,
                y= "Term",
                x= "Frequency",
                orientation= "h",
                text= "Frequency",
                title= "Top 10 Terms in Positive Reviews (Brand Strengths)",
                color= "Frequency",
                color_continuous_scale= CHART_PALETTE["sequential_emerald"]
            )
            fig_pos_terms.update_traces(texttemplate= "%{text:,}", textposition= "outside")
            fig_pos_terms = apply_chart_theme(fig_pos_terms, height= 350, show_legend= False)
            st.plotly_chart(fig_pos_terms, use_container_width= True)

    with kw_c2:
        if "negative_terms" in p5_data:
            neg_df = p5_data["negative_terms"].head(10).sort_values("Frequency", ascending= True)
            fig_neg_terms = px.bar(
                neg_df,
                y= "Term",
                x= "Frequency",
                orientation= "h",
                text= "Frequency",
                title= "Top 10 Terms in Negative Reviews (Operational Friction)",
                color= "Frequency",
                color_continuous_scale= CHART_PALETTE["sequential_rose"]
            )
            fig_neg_terms.update_traces(texttemplate= "%{text:,}", textposition= "outside")
            fig_neg_terms = apply_chart_theme(fig_neg_terms, height= 350, show_legend= False)
            st.plotly_chart(fig_neg_terms, use_container_width= True)

    st.markdown("---")

    # ==========================================================================
    # SECTION 3: LIVE REVIEW SENTIMENT INFERENCE & HUMAN VALIDATION
    # ==========================================================================
    st.subheader("3. Live Review Sentiment Inference & Human-in-the-Loop Validation")
    st.write(
        "Test customer review text in real-time against the DistilBERT sentiment pipeline. "
        "Keep in mind the critical validation rule established in Phase 5: "
        "*the model's confidence score reflects certainty in its prediction, not an objective guarantee of empirical accuracy.*"
    )

    live_review = st.text_area(
        "Enter customer review text for live transformer evaluation:",
        value= "The customer service team was swift and resolved my delivery problem in minutes. Very impressed!",
        height= 80
    )
    if st.button("Evaluate Review Sentiment", key="btn_eval_sent"):
        if live_review.strip():
            pipe = sentiment_pipeline_loader() if callable(sentiment_pipeline_loader) else sentiment_pipeline_loader
            if pipe:
                try:
                    res = pipe(live_review[:512])[0]
                    lbl = res["label"].capitalize()
                    sc = res["score"]
                    col_res1, col_res2 = st.columns([1, 2])
                    with col_res1:
                        if lbl == "Positive":
                            st.markdown(
                                '<div class="rec-high" style="padding:14px 18px !important;">'
                                '<b>Positive Sentiment Detected</b><br>'
                                '<span style="font-size:0.85rem; opacity:0.9;">Customer text expresses brand advocacy and operational satisfaction.</span>'
                                '</div>',
                                unsafe_allow_html= True
                            )
                        elif lbl == "Negative":
                            st.markdown(
                                '<div class="rec-low" style="padding:14px 18px !important;">'
                                '<b>Negative Sentiment Detected</b><br>'
                                '<span style="font-size:0.85rem; opacity:0.9;">Customer text expresses operational pain points or checkout friction.</span>'
                                '</div>',
                                unsafe_allow_html= True
                            )
                        else:
                            st.markdown(
                                '<div class="rec-med" style="padding:14px 18px !important;">'
                                'ℹ️ <b>Neutral Inquiry Detected</b><br>'
                                '<span style="font-size:0.85rem; opacity:0.9;">Informational or non-committal communication tone.</span>'
                                '</div>',
                                unsafe_allow_html= True
                            )
                    with col_res2:
                        st.metric("Model Confidence Score", f"{sc * 100:.1f}%")
                        st.progress(sc)
                        st.caption("Confidence score reflects model probability; human validation recommended for boundary reviews.")
                except Exception as e:
                    st.error(f"Inference error: {e}")
            else:
                st.warning("Sentiment pipeline offline.")
