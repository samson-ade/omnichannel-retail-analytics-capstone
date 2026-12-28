"""Universal Dashboard Tabs Package."""

import sys
import numpy as np

# Compatibility fixes for NumPy 2.x and legacy dependencies (e.g. bottleneck, numexpr, xarray, plotly)
sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None
sys.modules["xarray"] = None
if not hasattr(np, "unicode_"):
    np.unicode_ = np.str_
if not hasattr(np, "bytes_"):
    np.bytes_ = bytes

from .styles import apply_custom_styles, CHART_PALETTE, apply_chart_theme
from .tab_executive_summary import render_tab_executive_summary
from .tab0_conceptual_framework import render_tab_journey
from .tab1_phase1 import render_tab1_phase1
from .tab2_phase2 import render_tab2_phase2
from .tab3_phase3 import render_tab3_phase3
from .tab4_phase4 import render_tab4_phase4
from .tab5_phase5 import render_tab5_phase5, load_sentiment_pipeline
from .tab6_phase6 import render_tab6_phase6, validate_prediction_data, make_predictions

__all__ = [
    "apply_custom_styles",
    "CHART_PALETTE",
    "apply_chart_theme",
    "render_tab_executive_summary",
    "render_tab_journey",
    "render_tab1_phase1",
    "render_tab2_phase2",
    "render_tab3_phase3",
    "render_tab4_phase4",
    "render_tab5_phase5",
    "load_sentiment_pipeline",
    "render_tab6_phase6",
    "validate_prediction_data",
    "make_predictions",
]
