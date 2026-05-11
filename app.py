"""HotelSense — Home & Instructions (entry point)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

import streamlit as st
import plotly.express as px
import pandas as pd
from utils import apply_base_styles, load_sidebar, inject_footer, load_eval_results

apply_base_styles()
active_model = load_sidebar("Home")

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom:0.5rem;'>
  <h1 style='font-size:3rem; font-weight:900; color:#1B2A3B;
             margin-bottom:-10px; letter-spacing:-1.5px;'>HotelSense</h1>
  <h2 style='font-size:1.5rem; font-weight:400; color:#5a7a95;
             margin-top:0;'>Hotel Demand & Energy Intelligence</h2>
</div>
""", unsafe_allow_html=True)

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Project Overview")
    eval_res = load_eval_results()
    acc = eval_res[active_model]["accuracy"]
    st.write(f"""
**HotelSense** is an intelligent decision support system that helps hotel operators
manage inventory and energy resources more effectively.

Getting energy and staffing right is a constant balancing act for hotel managers.
Too many resources and costs spiral; too few and guest satisfaction suffers.
This platform uses historical booking data to forecast demand spikes and estimate
energy consumption, so you are always prepared.

The app is currently powered by the **{active_model}** algorithm (accuracy: **{acc}%**),
giving you the flexibility to test different predictive approaches.
""")
    st.markdown(
        "**Dataset Source:** "
        "[Hotel Booking Demand — Kaggle](https://www.kaggle.com/datasets/"
        "jessemostipak/hotel-booking-demand)"
    )

with col_right:
    with st.container(border=True):
        st.write("**Qasim Hussain**")
        st.caption("cs447 Machine Learning")

st.divider()

# ── How to Use ───────────────────────────────────────────────────────────────
st.subheader("How to Use HotelSense")
st.write("Here is a quick guide on how to navigate the platform and make the most of the data:")

with st.expander("Step 1: Engine Configuration (Sidebar)", expanded=True):
    st.write("""
Look at the left sidebar under the **Engine Config** section.
You can switch between three machine learning models:

* **Random Forest:** A highly stable ensemble of decision trees — robust and interpretable.
* **XGBoost:** A powerful gradient boosting algorithm for complex demand patterns.
* **Logistic Regression:** A reliable baseline model that is fast and easy to explain.

When you change the model, the entire application updates instantly to reflect your choice.
""")

with st.expander("Step 2: Demand Forecaster"):
    st.write("""
Navigate to the **Demand Forecaster** page (left sidebar) to generate live predictions.

* **Single Entry Prediction:** Select hotel type, month, guest count, stay length, and price.
  The system predicts demand level with a confidence score and estimated energy usage.
* **Batch Prediction:** Upload a CSV to process multiple bookings at once and download results.
""")

with st.expander("Step 3: Hotel Analytics"):
    st.write("""
The **Hotel Analytics** dashboard gives a big-picture view of the historical data.

Explore a global demand hotspot map, seasonal booking trends, price impact analysis,
and top market comparisons.
""")

with st.expander("Step 4: Model Evaluation"):
    st.write("""
The **Model Evaluation** page shows how the AI makes its decisions transparently.

Review the confusion matrix, SHAP feature importance charts, classification report,
and accuracy comparison across all three algorithms.
""")

st.divider()

# ── Gantt Chart ──────────────────────────────────────────────────────────────
st.subheader("Project Development Journey")

gantt_data = pd.DataFrame([
    {"Task": "Research & Dataset Selection",    "Start": "2026-03-22", "Finish": "2026-04-04", "Phase": "Planning"},
    {"Task": "Data Cleaning & Preprocessing",   "Start": "2026-04-05", "Finish": "2026-04-14", "Phase": "Data Engineering"},
    {"Task": "Feature Engineering & Labelling", "Start": "2026-04-10", "Finish": "2026-04-20", "Phase": "Data Engineering"},
    {"Task": "ML Model Training (Multi-Model)", "Start": "2026-04-18", "Finish": "2026-05-01", "Phase": "AI Development"},
    {"Task": "SHAP Explainability Integration", "Start": "2026-04-28", "Finish": "2026-05-06", "Phase": "AI Development"},
    {"Task": "Streamlit UI & Analytics Pages",  "Start": "2026-04-25", "Finish": "2026-05-10", "Phase": "Frontend"},
    {"Task": "Batch Inference Integration",     "Start": "2026-05-05", "Finish": "2026-05-12", "Phase": "Backend"},
    {"Task": "Final Testing & Report Writing",  "Start": "2026-05-10", "Finish": "2026-05-20", "Phase": "Submission"},
])
color_map = {
    "Planning":         "#5BC0EB",
    "Data Engineering": "#E84855",
    "AI Development":   "#F0A500",
    "Frontend":         "#3BB273",
    "Backend":          "#4A4E9A",
    "Submission":       "#A855BD",
}
fig = px.timeline(
    gantt_data, x_start="Start", x_end="Finish", y="Task",
    color="Phase", color_discrete_map=color_map,
    category_orders={"Task": gantt_data["Task"].tolist()[::-1]},
)
fig.update_layout(
    height=380, paper_bgcolor="white", plot_bgcolor="white",
    margin=dict(l=10, r=10, t=10, b=10),
    legend_title_text="Phase", xaxis_title="", yaxis_title="",
    font=dict(size=12),
)
st.plotly_chart(fig, use_container_width=True)

inject_footer()
