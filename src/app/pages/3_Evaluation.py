import sys
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent.parent.resolve()))
from app.utils import (
    apply_base_styles, load_sidebar, inject_footer,
    load_eval_results, load_shap_data,
)

apply_base_styles()
active_model = load_sidebar("Evaluation")

st.markdown("""
<h1 style='font-size:2.2rem; font-weight:800; color:#1B2A3B; margin-bottom:0.2rem;'>
Algorithmic Integrity & Evaluation
</h1>
<p style='color:#6b7a8d; margin-top:0;'>
Transparent model assessment — understand exactly how the AI makes its decisions.
</p>
""", unsafe_allow_html=True)

eval_results = load_eval_results()
shap_data    = load_shap_data()
res          = eval_results[active_model]

# ── Row 1: Confusion Matrix + SHAP ──────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Confusion Matrix (Test Set)")
    st.caption("Assessing class-level prediction performance on unseen data.")

    cm = res["confusion_matrix"]
    # cm[0][0]=TN, cm[0][1]=FP, cm[1][0]=FN, cm[1][1]=TP
    z  = [[cm[0][0], cm[0][1]],
          [cm[1][0], cm[1][1]]]
    labels_x = ["Normal Demand", "High Demand"]
    labels_y = ["Normal Demand", "High Demand"]

    fig_cm = go.Figure(data=go.Heatmap(
        z=z,
        x=labels_x, y=labels_y,
        colorscale="Blues",
        showscale=False,
        text=[[str(z[i][j]) for j in range(2)] for i in range(2)],
        texttemplate="%{text}",
        textfont=dict(size=22, color="white"),
    ))
    fig_cm.update_layout(
        xaxis_title="Predicted",
        yaxis_title="Actual",
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=60, r=20, t=20, b=60),
        height=320,
        xaxis=dict(side="bottom"),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with col2:
    st.markdown("#### AI Decision Drivers (SHAP Feature Importance)")
    st.caption(
        "Mean absolute SHAP values show which features most influence the prediction. "
        "Higher = stronger impact on demand classification."
    )

    sv     = np.array(shap_data["shap_values"])
    feat_names = shap_data["feature_names"]
    mean_abs   = np.abs(sv).mean(axis=0)

    shap_df = (
        pd.DataFrame({"Feature": feat_names, "Importance": mean_abs})
        .sort_values("Importance", ascending=False)
        .head(10)
    )

    FEATURE_LABELS = {
        "hotel_enc":   "Hotel Type",
        "month_num":   "Arrival Month",
        "adults":      "No. of Adults",
        "total_stay":  "Total Stay (nights)",
        "lead_time":   "Lead Time (days)",
        "adr":         "Avg Daily Rate (£)",
        "meal_enc":    "Meal Plan",
        "market_enc":  "Market Segment",
        "country_enc": "Country",
        "channel_enc": "Booking Channel",
        "season_enc":  "Season",
        "room_enc":    "Room Type",
        "is_holiday":  "Holiday Flag",
        "total_of_special_requests": "Special Requests",
        "stays_in_weekend_nights":   "Weekend Nights",
        "stays_in_week_nights":      "Weekday Nights",
    }
    shap_df["Feature"] = shap_df["Feature"].map(
        lambda x: FEATURE_LABELS.get(x, x)
    )

    fig_shap = px.bar(
        shap_df.sort_values("Importance"),
        x="Importance", y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
        labels={"Importance": "Mean |SHAP Value|", "Feature": ""},
    )
    fig_shap.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10),
        coloraxis_showscale=False,
        height=320,
    )
    st.plotly_chart(fig_shap, use_container_width=True)

st.divider()

# ── Row 2: Classification Report ────────────────────────────────────────────
st.markdown("#### Classification Report")
st.caption(
    "Evaluation included precision, recall, and F1-score to rigorously assess "
    "class-level performance beyond overall accuracy."
)

report = res["classification_report"]
rows   = []
label_map = {"0": "Normal Demand (0)", "1": "High Demand (1)"}
for key in ["0", "1", "macro avg", "weighted avg"]:
    if key in report:
        d = report[key]
        rows.append({
            "Class":     label_map.get(key, key),
            "Precision": round(d.get("precision", 0), 3),
            "Recall":    round(d.get("recall", 0), 3),
            "F1-Score":  round(d.get("f1-score", 0), 3),
            "Support":   int(d.get("support", 0)),
        })

report_df = pd.DataFrame(rows).set_index("Class")
st.dataframe(report_df, use_container_width=True)

st.divider()

# ── Row 3: Model Comparison ──────────────────────────────────────────────────
st.markdown("#### Model Accuracy Comparison")
st.caption("Side-by-side accuracy of all three trained models on the same test set.")

comparison = pd.DataFrame([
    {"Model": name, "Accuracy (%)": r["accuracy"]}
    for name, r in eval_results.items()
]).sort_values("Accuracy (%)", ascending=False)

colors = []
for m in comparison["Model"]:
    colors.append("#D94F3D" if m == active_model else "#95aec8")

fig_comp = go.Figure(go.Bar(
    x=comparison["Model"],
    y=comparison["Accuracy (%)"],
    marker_color=colors,
    text=[f"{v}%" for v in comparison["Accuracy (%)"]],
    textposition="outside",
))
fig_comp.update_layout(
    paper_bgcolor="white", plot_bgcolor="white",
    margin=dict(l=20, r=20, t=20, b=20),
    yaxis=dict(range=[95, 100.5], title="Accuracy (%)"),
    xaxis_title="",
    height=320,
    showlegend=False,
)
st.plotly_chart(fig_comp, use_container_width=True)
st.caption(f"Active model highlighted in red: **{active_model}**.")

st.divider()

# ── Row 4: SHAP Beeswarm Data ────────────────────────────────────────────────
st.markdown("#### SHAP Value Distribution (Top Features)")
st.caption(
    "Each dot is one test sample. Colour = feature value (red = high, blue = low). "
    "Position on x-axis shows impact on model output."
)

sv_arr     = np.array(shap_data["shap_values"])
shap_X_df  = shap_data["shap_X"]
top_feats  = shap_df.sort_values("Importance", ascending=False)["Feature"].head(6).tolist()
orig_names = [k for k, v in FEATURE_LABELS.items() if v in top_feats]

fig_bee = go.Figure()
for i, feat in enumerate(orig_names[:6]):
    if feat not in shap_X_df.columns:
        continue
    feat_vals  = shap_X_df[feat].values
    sv_col     = sv_arr[:, list(shap_X_df.columns).index(feat)]
    norm_vals  = (feat_vals - feat_vals.min()) / (feat_vals.ptp() + 1e-9)
    label      = FEATURE_LABELS.get(feat, feat)

    fig_bee.add_trace(go.Scatter(
        x=sv_col,
        y=[label] * len(sv_col),
        mode="markers",
        marker=dict(
            size=4,
            color=norm_vals,
            colorscale="RdBu_r",
            opacity=0.6,
            cmin=0, cmax=1,
        ),
        name=label,
        showlegend=False,
    ))

fig_bee.add_vline(x=0, line_dash="dash", line_color="#aaa", line_width=1)
fig_bee.update_layout(
    paper_bgcolor="white", plot_bgcolor="#f9f9f9",
    margin=dict(l=10, r=10, t=10, b=40),
    xaxis_title="SHAP Value (impact on model output)",
    yaxis_title="",
    height=360,
    annotations=[
        dict(x=-0.35, y=-0.12, xref="paper", yref="paper",
             text="← Pushes towards Normal Demand", showarrow=False,
             font=dict(size=10, color="#666")),
        dict(x=0.9, y=-0.12, xref="paper", yref="paper",
             text="Pushes towards High Demand →", showarrow=False,
             font=dict(size=10, color="#666")),
    ],
)
st.plotly_chart(fig_bee, use_container_width=True)

inject_footer()
