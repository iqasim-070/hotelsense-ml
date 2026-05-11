import sys
from pathlib import Path
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent.parent.resolve()))
from app.utils import apply_base_styles, load_sidebar, inject_footer, load_clean_data

apply_base_styles()
active_model = load_sidebar("Analytics")

st.markdown("""
<h1 style='font-size:2.2rem; font-weight:800; color:#1B2A3B; margin-bottom:0.2rem;'>
Hotel Analytics Dashboard
</h1>
<p style='color:#6b7a8d; margin-top:0;'>
Exploring historical booking patterns, demand distribution, and price dynamics.
</p>
""", unsafe_allow_html=True)

df = load_clean_data()

MONTH_ORDER = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]
MONTH_NUM   = {m: i+1 for i, m in enumerate(MONTH_ORDER)}

# ── KPI Row ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
total_bookings  = len(df)
high_demand_pct = df["demand_label"].mean() * 100
n_markets       = df["country"].nunique()
avg_adr         = df["adr"].mean()

k1.metric("Total Bookings Analysed",  f"{total_bookings:,}")
k2.metric("High Demand Occurrence",   f"{high_demand_pct:.1f}%")
k3.metric("Active Markets (Countries)",f"{n_markets}")
k4.metric("Avg Daily Rate",           f"£{avg_adr:.2f}")

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Map + Pie ─────────────────────────────────────────────────────────
col1, col2 = st.columns([1.6, 1])

with col1:
    st.markdown("#### Global Demand Hotspots (High Demand Probability)")
    st.caption("Choropleth map showing high-demand booking share per country.")
    country_demand = (
        df.groupby("country")
        .agg(total=("demand_label", "count"), high=("demand_label", "sum"))
        .reset_index()
    )
    country_demand["prob"] = (country_demand["high"] / country_demand["total"] * 100).round(1)
    fig_map = px.choropleth(
        country_demand, locations="country", locationmode="ISO-3",
        color="prob", hover_name="country",
        color_continuous_scale="Blues",
        labels={"prob": "High Demand %"},
        range_color=[0, 100],
    )
    fig_map.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(title="High Demand %", len=0.6),
        geo=dict(showframe=False, showcoastlines=True, projection_type="natural earth"),
        paper_bgcolor="white",
        height=300,
    )
    st.plotly_chart(fig_map, use_container_width=True)

with col2:
    st.markdown("#### Overall Demand Distribution")
    st.caption("Share of bookings classified as High vs Normal demand.")
    demand_counts = df["demand_label"].value_counts().reset_index()
    demand_counts.columns = ["label", "count"]
    demand_counts["label"] = demand_counts["label"].map(
        {1: "High Demand (Restock Required)", 0: "Normal / Low Demand"}
    )
    fig_pie = px.pie(
        demand_counts, values="count", names="label",
        color="label",
        color_discrete_map={
            "High Demand (Restock Required)": "#E67E22",
            "Normal / Low Demand":            "#3498DB",
        },
        hole=0.45,
    )
    fig_pie.update_traces(textinfo="percent+label", textfont_size=12)
    fig_pie.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="white",
        height=300,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 2: Monthly Trends + Top Countries ────────────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.markdown("#### Monthly Demand Seasonality")
    st.caption("Total bookings per month, split by demand level.")
    df["month_order"] = df["arrival_date_month"].map(MONTH_NUM)
    monthly = (
        df.groupby(["arrival_date_month", "demand_label", "month_order"])
        .size().reset_index(name="count")
    )
    monthly["Demand"] = monthly["demand_label"].map(
        {1: "High Demand", 0: "Normal Demand"}
    )
    monthly = monthly.sort_values("month_order")
    fig_month = px.bar(
        monthly, x="arrival_date_month", y="count",
        color="Demand",
        color_discrete_map={"High Demand": "#E67E22", "Normal Demand": "#3498DB"},
        category_orders={"arrival_date_month": MONTH_ORDER},
        labels={"arrival_date_month": "Month", "count": "Total Bookings"},
        barmode="stack",
    )
    fig_month.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10),
        legend_title_text="",
        xaxis_tickangle=-30,
        height=320,
    )
    st.plotly_chart(fig_month, use_container_width=True)

with col4:
    st.markdown("#### Top 10 Markets by Booking Volume (Log Scale)")
    st.caption("Countries generating the most confirmed bookings.")
    top10 = (
        df["country"].value_counts().head(10).reset_index()
    )
    top10.columns = ["Country", "Bookings"]
    fig_bar = px.bar(
        top10, y="Country", x="Bookings",
        orientation="h",
        color="Bookings",
        color_continuous_scale="Blues",
        log_x=True,
        labels={"Bookings": "Total Bookings (Log)"},
        category_orders={"Country": top10["Country"].tolist()[::-1]},
    )
    fig_bar.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10),
        coloraxis_showscale=False,
        height=320,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 3: Price Scatter + Box ───────────────────────────────────────────────
col5, col6 = st.columns(2)

with col5:
    st.markdown("#### Price Impact on Demand Volume")
    st.caption("Relationship between ADR and total guests, coloured by demand level.")
    sample = df.sample(min(3000, len(df)), random_state=42)
    sample["Demand"] = sample["demand_label"].map(
        {1: "High Demand (Restock Required)", 0: "Normal/Low Demand"}
    )
    fig_scatter = px.scatter(
        sample, x="adr", y="total_guests",
        color="Demand",
        color_discrete_map={
            "High Demand (Restock Required)": "#E67E22",
            "Normal/Low Demand":              "#3498DB",
        },
        opacity=0.5,
        labels={"adr": "Average Daily Rate (£)", "total_guests": "Total Guests"},
        range_x=[0, 250], range_y=[0, 10],
    )
    fig_scatter.update_traces(marker=dict(size=4))
    fig_scatter.update_layout(
        paper_bgcolor="white", plot_bgcolor="#f9f9f9",
        margin=dict(l=10, r=10, t=10, b=10),
        legend_title_text="",
        height=320,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col6:
    st.markdown("#### ADR Distribution by Demand Level")
    st.caption("Price spread (£) for Normal vs High demand bookings.")
    df["Demand"] = df["demand_label"].map(
        {1: "High Demand", 0: "Normal Demand"}
    )
    fig_box = px.box(
        df, x="Demand", y="adr",
        color="Demand",
        color_discrete_map={"High Demand": "#E67E22", "Normal Demand": "#3498DB"},
        labels={"adr": "Price (£)", "Demand": ""},
        points=False,
    )
    fig_box.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        height=320,
        yaxis=dict(range=[0, 100]),
    )
    st.plotly_chart(fig_box, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 4: Beeswarm + Hotel Type comparison ──────────────────────────────────
st.markdown("#### Data Density: Lead Time vs Demand (Strip Plot)")
st.caption(
    "Visualising the density of advance booking days. "
    "Data randomly sampled to 500 points for UI performance."
)

strip_sample = df.sample(500, random_state=7)
strip_sample["Demand"] = strip_sample["demand_label"].map(
    {1: "High Demand\n(Restock Required)", 0: "Normal/Low Demand"}
)
fig_strip = px.strip(
    strip_sample, x="Demand", y="lead_time",
    color="Demand",
    color_discrete_map={
        "High Demand\n(Restock Required)": "#E67E22",
        "Normal/Low Demand":               "#3498DB",
    },
    labels={"lead_time": "Lead Time (Days)", "Demand": ""},
    stripmode="overlay",
)
fig_strip.update_traces(marker=dict(size=4, opacity=0.65))
fig_strip.update_layout(
    paper_bgcolor="white", plot_bgcolor="#f9f9f9",
    margin=dict(l=10, r=10, t=10, b=10),
    showlegend=False,
    height=350,
    yaxis=dict(range=[0, 500]),
)
st.plotly_chart(fig_strip, use_container_width=True)

# ── Row 5: Energy by Month ───────────────────────────────────────────────────
st.markdown("#### Monthly Energy Consumption Estimate")
st.caption("Total predicted energy (kWh) per arrival month across all bookings.")
energy_month = (
    df.groupby(["arrival_date_month", "month_order"])["energy_kwh"]
    .sum().reset_index().sort_values("month_order")
)
fig_energy = px.bar(
    energy_month, x="arrival_date_month", y="energy_kwh",
    color="energy_kwh",
    color_continuous_scale="Teal",
    category_orders={"arrival_date_month": MONTH_ORDER},
    labels={"arrival_date_month": "Month", "energy_kwh": "Total kWh"},
)
fig_energy.update_layout(
    paper_bgcolor="white", plot_bgcolor="white",
    margin=dict(l=10, r=10, t=10, b=10),
    coloraxis_showscale=False,
    xaxis_tickangle=-30,
    height=300,
)
st.plotly_chart(fig_energy, use_container_width=True)

inject_footer()
