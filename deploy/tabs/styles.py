"""Custom CSS Styling and Design System for Universal Capstone Dashboard."""

import streamlit as st


def apply_custom_styles():
    st.markdown("""
<style>
    /* Global Typography & Canvas Smoothing */
    html, body, [class*= "css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        color: #1e293b;
    }
    
    .stApp {
        background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
    }
    
    /* Top Header Container */
    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #312e81 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 28px 32px;
        color: #ffffff;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin-bottom: 8px;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #cbd5e1;
        line-height: 1.5;
        max-width: 950px;
    }
    
    /* User Journey Stepper: Translucent & Seamless */
    .journey-stepper {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(255, 255, 255, 0.55);
        backdrop-filter: blur(12px) saturate(160%);
        -webkit-backdrop-filter: blur(12px) saturate(160%);
        border: 1px solid rgba(226, 232, 240, 0.45);
        border-radius: 14px;
        padding: 12px 20px;
        margin-bottom: 24px;
        box-shadow: 0 2px 10px -2px rgba(15, 23, 42, 0.02);
    }
    .step-item {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
    }
    .step-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 50%;
        background: rgba(226, 232, 240, 0.7);
        color: #475569;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .step-active .step-num {
        background: #4f46e5;
        color: #ffffff;
    }
    .step-active {
        color: #1e1b4b;
        font-weight: 700;
    }
    .step-arrow {
        color: #cbd5e1;
        font-size: 0.9rem;
    }
    
    /* Metric Card Styling: Soft, Translucent, Seamless Feathered Border */
    div[data-testid= "stMetric"] {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.8) 0%, rgba(248, 250, 252, 0.6) 100%) !important;
        backdrop-filter: blur(12px) saturate(160%);
        -webkit-backdrop-filter: blur(12px) saturate(160%);
        border: 1px solid rgba(226, 232, 240, 0.45) !important;
        border-radius: 14px !important;
        padding: 16px 20px !important;
        box-shadow: 0 4px 16px -2px rgba(15, 23, 42, 0.02), 0 1px 3px 0 rgba(15, 23, 42, 0.015) !important;
        transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
    }
    div[data-testid= "stMetric"]:hover {
        background: rgba(255, 255, 255, 0.92) !important;
        border-color: rgba(99, 102, 241, 0.22) !important;
        box-shadow: 0 8px 24px -4px rgba(79, 70, 229, 0.06), 0 2px 6px -1px rgba(15, 23, 42, 0.02) !important;
    }
    div[data-testid= "stMetric"] label {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #64748b !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid= "stMetric"] div[data-testid="stMetricValue"] {
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
    }
    
    /* Elevation Card Containers: Seamless Frosted Border */
    .ui-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.78) 0%, rgba(248, 250, 252, 0.65) 100%) !important;
        backdrop-filter: blur(14px) saturate(160%);
        -webkit-backdrop-filter: blur(14px) saturate(160%);
        border: 1px solid rgba(226, 232, 240, 0.45) !important;
        border-radius: 16px !important;
        padding: 22px 26px !important;
        margin-bottom: 22px !important;
        box-shadow: 0 6px 20px -4px rgba(15, 23, 42, 0.025), 0 2px 6px -1px rgba(15, 23, 42, 0.015) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .ui-card:hover {
        border-color: rgba(148, 163, 184, 0.3) !important;
        box-shadow: 0 10px 25px -4px rgba(15, 23, 42, 0.04) !important;
    }
    .ui-card-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .ui-card-sub {
        font-size: 0.9rem;
        color: #64748b;
        margin-bottom: 14px;
    }
    
    /* Variable Pill Badges */
    .var-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 2px 4px;
    }
    .badge-dep {
        background-color: rgba(254, 226, 226, 0.7);
        color: #991b1b;
        border: 1px solid rgba(254, 202, 202, 0.5);
    }
    .badge-indep {
        background-color: rgba(224, 242, 254, 0.7);
        color: #0369a1;
        border: 1px solid rgba(186, 230, 253, 0.5);
    }
    .badge-phase {
        background-color: rgba(237, 233, 254, 0.7);
        color: #5b21b6;
        border: 1px solid rgba(221, 214, 254, 0.5);
    }
    
    /* Takeaway Callout Boxes: Integrated Soft Boundary */
    .takeaway-box {
        background: rgba(248, 250, 252, 0.65) !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(226, 232, 240, 0.4) !important;
        border-left: 3.5px solid #4f46e5 !important;
        border-radius: 0 12px 12px 0 !important;
        padding: 14px 18px !important;
        margin: 16px 0 !important;
        color: #334155 !important;
        font-size: 0.92rem !important;
        line-height: 1.5 !important;
        box-shadow: 0 2px 8px -2px rgba(15, 23, 42, 0.02) !important;
    }
    .takeaway-title {
        font-weight: 700;
        color: #1e1b4b;
        margin-bottom: 4px;
    }
    
    /* Streamlit Native Expanders: Soft Glass Styling */
    div[data-testid= "stExpander"] {
        background: rgba(255, 255, 255, 0.6) !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(226, 232, 240, 0.45) !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 8px -2px rgba(15, 23, 42, 0.015) !important;
    }
    
    /* Tabs: Subtle Seamless Navigation */
    button[data-baseweb= "tab"] {
        border-radius: 8px 8px 0 0 !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        color: #64748b !important;
        padding: 10px 16px !important;
        transition: all 0.2s ease !important;
    }
    button[data-baseweb= "tab"][aria-selected= "true"] {
        color: #4f46e5 !important;
        border-bottom-color: #4f46e5 !important;
    }
    
    /* Buttons: Frosted with Indigo Brand Accent */
    div.stButton > button {
        background: rgba(255, 255, 255, 0.85) !important;
        border: 1px solid rgba(226, 232, 240, 0.8) !important;
        border-radius: 10px !important;
        color: #1e293b !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 8px 16px !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }
    div.stButton > button:hover {
        background: #4f46e5 !important;
        color: #ffffff !important;
        border-color: #4f46e5 !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.25) !important;
    }

    /* Strategic Recommendation Banners: Executive Dark Navy/Indigo with Frosted Accent Borders */
    .rec-high {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #064e3b 100%) !important;
        border: 1px solid rgba(16, 185, 129, 0.45) !important;
        color: #ffffff !important;
        padding: 20px 24px !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 24px -4px rgba(16, 185, 129, 0.2) !important;
    }
    .rec-med {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #78350f 100%) !important;
        border: 1px solid rgba(245, 158, 11, 0.45) !important;
        color: #ffffff !important;
        padding: 20px 24px !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 24px -4px rgba(245, 158, 11, 0.2) !important;
    }
    .rec-low {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #7f1d1d 100%) !important;
        border: 1px solid rgba(239, 68, 68, 0.45) !important;
        color: #ffffff !important;
        padding: 20px 24px !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 24px -4px rgba(239, 68, 68, 0.2) !important;
    }

    /* =========================================================================
       MULTI-DEVICE RESPONSIVE ARCHITECTURE (Desktop ↔ Tablet ↔ Mobile)
       ========================================================================= */

    /* Fluid Column Flex-Wrapping for Responsive Layouts */
    div[data-testid= "stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 12px !important;
    }

    /* Tablet Breakpoint (≤ 1024px) */
    @media (max-width: 1024px) {
        .hero-container {
            padding: 22px 24px !important;
        }
        .hero-title {
            font-size: 1.75rem !important;
        }
        div[data-testid= "column"] {
            min-width: calc(33.333% - 14px) !important;
            flex: 1 1 calc(33.333% - 14px) !important;
        }
    }

    /* Mobile Breakpoint (≤ 768px) */
    @media (max-width: 768px) {
        .hero-container {
            padding: 18px 18px !important;
            border-radius: 14px !important;
        }
        .hero-container > div {
            flex-direction: column !important;
            align-items: flex-start !important;
            gap: 12px !important;
        }
        .hero-title {
            font-size: 1.45rem !important;
            line-height: 1.25 !important;
        }
        .hero-subtitle {
            font-size: 0.88rem !important;
            line-height: 1.45 !important;
        }
        
        /* Stepper: Smooth Touch-Scrollable Progress Rail */
        .journey-stepper {
            overflow-x: auto !important;
            white-space: nowrap !important;
            justify-content: flex-start !important;
            gap: 14px !important;
            padding: 10px 14px !important;
            -webkit-overflow-scrolling: touch !important;
            scrollbar-width: none !important;
        }
        .journey-stepper::-webkit-scrollbar {
            display: none !important;
        }
        .step-item {
            flex-shrink: 0 !important;
            font-size: 0.78rem !important;
        }
        .step-num {
            width: 22px !important;
            height: 22px !important;
            font-size: 0.7rem !important;
        }
        .step-arrow {
            flex-shrink: 0 !important;
            font-size: 0.8rem !important;
        }

        /* Responsive Metric Cards: 2-per-row grid on mobile */
        div[data-testid= "column"] {
            min-width: calc(50% - 8px) !important;
            flex: 1 1 calc(50% - 8px) !important;
        }
        div[data-testid= "stMetric"] {
            padding: 12px 14px !important;
            border-radius: 12px !important;
        }
        div[data-testid= "stMetric"] label {
            font-size: 0.72rem !important;
        }
        div[data-testid= "stMetric"] div[data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
        }

        /* Tab Bar: Smooth Touch-Scrollable Rail */
        div[data-baseweb= "tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch !important;
            scrollbar-width: none !important;
            gap: 4px !important;
            padding-bottom: 4px !important;
        }
        div[data-baseweb= "tab-list"]::-webkit-scrollbar {
            display: none !important;
        }
        button[data-baseweb= "tab"] {
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            padding: 8px 12px !important;
            font-size: 0.82rem !important;
        }

        /* Buttons & Presets */
        div[data-testid= "stButton"] button {
            width: 100% !important;
            padding: 8px 10px !important;
            font-size: 0.78rem !important;
            border-radius: 10px !important;
        }

        /* Card Container Padding & Spacing */
        .ui-card {
            padding: 16px 18px !important;
            border-radius: 14px !important;
            margin-bottom: 16px !important;
        }
        .ui-card-header {
            font-size: 1.05rem !important;
        }
        .ui-card-sub {
            font-size: 0.82rem !important;
            margin-bottom: 10px !important;
        }
        .takeaway-box {
            padding: 12px 14px !important;
            font-size: 0.85rem !important;
        }
    }

    /* Small Mobile Phones (≤ 480px) */
    @media (max-width: 480px) {
        .hero-title {
            font-size: 1.25rem !important;
        }
        div[data-testid="column"] {
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
        }
    }
</style>
""", unsafe_allow_html= True)


# ==============================================================================
# UNIFIED COLOR PALETTE & VISUAL DESIGN SYSTEM FOR ALL CHARTS
# ==============================================================================
CHART_PALETTE = {
    # Core Primary Series (Used for main bars, spend, volume across all tabs)
    "primary": "#4f46e5",         # Indigo 600
    "primary_light": "#818cf8",   # Indigo 400
    "primary_dark": "#3730a3",    # Indigo 800

    # Secondary Accent (Used for transaction count dual-axis lines across all tabs)
    "secondary": "#f59e0b",       # Amber 500
    "secondary_dark": "#d97706",  # Amber 600

    # Categorical Outcomes / Target & Sentiment (Standard across all charts)
    "success": "#10b981",         # Emerald 500 (Responded / Promoters / High Priority / Positive)
    "warning": "#f59e0b",         # Amber 500 (Passives / Medium Opportunity / Neutral)
    "danger": "#ef4444",          # Crimson 500 (No Response / Detractors / Low Priority / Negative)
    "neutral": "#94a3b8",         # Slate 400 (Non-Members / Baseline)
    "neutral_dark": "#64748b",    # Slate 500

    # Discrete Outcome Maps
    "binary_response": {
        "Responded (Class 1)": "#4f46e5",
        "No Response Expected (Class 0)": "#94a3b8",
        "Responded (1)": "#4f46e5",
        "No Response (0)": "#94a3b8",
        "Will Respond Likely (Class 1)": "#4f46e5"
    },

    "odds_ratios": {
        "Increases Odds (> 1.0)": "#4f46e5",
        "Decreases Odds (< 1.0)": "#f59e0b"
    },

    "nps_tiers": {
        "Promoter (9-10)": "#10b981",
        "Passive (7-8)": "#f59e0b",
        "Detractor (0-6)": "#ef4444"
    },

    "targeting_tiers": {
        "High Priority (≥60%)": "#4f46e5",
        "Medium Opportunity (40-59%)": "#f59e0b",
        "Low Priority (<40%)": "#94a3b8",
        "🔥 High Priority (≥60%)": "#4f46e5",
        "⚡ Medium Opportunity (40-59%)": "#f59e0b",
        "💤 Low Priority (<40%)": "#94a3b8"
    },

    "sentiment": {
        "Positive": "#4f46e5",
        "Neutral": "#94a3b8",
        "Negative": "#f43f5e"
    },

    "loyalty": {
        "Loyalty Member": "#4f46e5",
        "Non-Member": "#94a3b8"
    },

    "shopping_period": {
        "Morning": "#38bdf8",
        "Afternoon": "#4f46e5",
        "Evening": "#f59e0b"
    },

    # Continuous Sequential and Diverging Scales
    "sequential_indigo": [
        [0.0, "#e0e7ff"],
        [0.35, "#818cf8"],
        [0.75, "#4f46e5"],
        [1.0, "#312e81"]
    ],
    "sequential_emerald": [
        [0.0, "#d1fae5"],
        [0.35, "#6ee7b7"],
        [0.75, "#10b981"],
        [1.0, "#047857"]
    ],
    "sequential_rose": [
        [0.0, "#ffe4e6"],
        [0.35, "#fda4af"],
        [0.75, "#f43f5e"],
        [1.0, "#9f1239"]
    ],
    "diverging_rdbu": "RdBu_r"
}


def apply_chart_theme(fig, height= 360, show_legend= True, is_pie= False):
    """Applies a consistent, professional design theme to all Plotly figures."""
    fig.update_layout(
        font=dict(
            family= "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
            size= 12,
            color= "#1e293b"
        ),
        paper_bgcolor= "rgba(0,0,0,0)",
        plot_bgcolor= "rgba(0,0,0,0)",
        height= height,
        margin= dict(l= 15, r= 15, t= 40, b= 20),
        showlegend= show_legend,
        hoverlabel= dict(
            bgcolor= "#ffffff",
            font_size= 12,
            font_family= "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
            font_color= "#0f172a",
            bordercolor= "#cbd5e1"
        )
    )
    if not is_pie:
        fig.update_xaxes(
            gridcolor= "rgba(226, 232, 240, 0.7)",
            linecolor= "rgba(148, 163, 184, 0.4)",
            tickfont= dict(color= "#475569")
        )
        fig.update_yaxes(
            gridcolor= "rgba(226, 232, 240, 0.7)",
            linecolor= "rgba(148, 163, 184, 0.4)",
            tickfont= dict(color= "#475569")
        )
    return fig
