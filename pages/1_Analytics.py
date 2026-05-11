"""HotelSense — Hotel Analytics Dashboard"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils import apply_base_styles, load_sidebar, inject_footer, load_clean_data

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
k1.metric("Total Bookings Analysed",   f"{len(df):,}")
k2.metric("High Demand Occurrence",    f"{df['demand_label'].mean()*100:.1f}%")
k3.metric("Active Markets (Countries)",f"{df['country'].nunique()}")
k4.metric("Avg Daily Rate",            f"£{df['adr'].mean():.2f}")

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Map + Pie ─────────────────────────────────────────────────────────
col1, col2 = st.columns([1.6, 1])

with col1:
    st.markdown("#### Global Demand Hotspots (High Demand Probability)")
    st.caption("High-demand booking share per country of origin.")
    country_demand = (
        df.groupby("country")
        .agg(total=("demand_label","count"), high=("demand_label","sum"))
        .reset_index()
    )
    country_demand["prob"] = (
        country_demand["high"] / country_demand["total"] * 100
    ).round(1)
    fig_map = px.choropleth(
        country_demand, locations="country", locationmode="ISO-3",
        color="prob", hover_name="country",
        color_continuous_scale="Blues", labels={"prob":"High Demand %"},
        range_color=[0, 100],
    )
    fig_map.update_layout(
        margin=dict(l=0,r=0,t=0,b=0),
        coloraxis_colorbar=dict(title="High Demand %", len=0.6),
        geo=dict(showframe=False, showcoastlines=True, projection_type="natural earth"),
        paper_bgcolor="white", height=300,
    )
    st.plotly_chart(fig_map, use_container_width=True)

with col2:
    st.markdown("#### Overall Demand Distribution")
    st.caption("Share of bookings classified as High vs Normal demand.")
    demand_counts = df["demand_label"].value_counts().reset_index()
    demand_counts.columns = ["label","count"]
    demand_counts["label"] = demand_counts["label"].map(
        {1:"High Demand (Restock Required)", 0:"Normal / Low Demand"}
    )
    fig_pie = px.pie(
        demand_counts, values="count", names="label", hole=0.45,
        color="label",
        color_discrete_map={
            "High Demand (Restock Required)": "#E67E22",
            "Normal / Low Demand":            "#3498DB",
        },
    )
    fig_pie.update_traces(textinfo="percent+label", textfont_size=12)
    fig_pie.update_layout(
        showlegend=False, margin=dict(l=10,r=10,t=10,b=10),
        paper_bgcolor="white", height=300,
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
        df.groupby(["arrival_date_month","demand_label","month_order"])
        .size().reset_index(name="count")
    )
    monthly["Demand"] = monthly["demand_label"].map(
        {1:"High Demand", 0:"Normal Demand"}
    )
    monthly = monthly.sort_values("month_order")
    fig_month = px.bar(
        monthly, x="arrival_date_month", y="count", color="Demand",
        color_discrete_map={"High Demand":"#E67E22","Normal Demand":"#3498DB"},
        category_orders={"arrival_date_month": MONTH_ORDER},
        labels={"arrival_date_month":"Month","count":"Total Bookings"},
        barmode="stack",
    )
    fig_month.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10,r=10,t=10,b=10), legend_title_text="",
        xaxis_tickangle=-30, height=320,
    )
    st.plotly_chart(fig_month, use_container_width=True)

with col4:
    st.markdown("#### Top 10 Markets by Booking Volume (Log Scale)")
    st.caption("Countries generating the most confirmed bookings.")
    top10 = df["country"].value_counts().head(10).reset_index()
    top10.columns = ["Country","Bookings"]
    fig_bar = px.bar(
        top10, y="Country", x="Bookings", orientation="h",
        color="Bookings", color_continuous_scale="Blues", log_x=True,
        labels={"Bookings":"Total Bookings (Log)"},
        category_orders={"Country": top10["Country"].tolist()[::-1]},
    )
    fig_bar.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10,r=10,t=10,b=10), coloraxis_showscale=False, height=320,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 3: Price Scatter + Box ───────────────────────────────────────────────
col5, col6 = st.columns(2)

with col5:
    st.markdown("#### Price Impact on Demand Volume")
    st.caption("ADR vs total guests, coloured by demand level.")
    sample = df.sample(min(3000, len(df)), random_state=42)
    sample = sample.copy()
    sample["Demand"] = sample["demand_label"].map(
        {1:"High Demand (Restock Required)", 0:"Normal/Low Demand"}
    )
    fig_sc = px.scatter(
        sample, x="adr", y="total_guests", color="Demand", opacity=0.5,
        color_discrete_map={
            "High Demand (Restock Required)": "#E67E22",
            "Normal/Low Demand":              "#3498DB",
        },
        labels={"adr":"Average Daily Rate (£)","total_guests":"Total Guests"},
        range_x=[0,250], range_y=[0,10],
    )
    fig_sc.update_traces(marker=dict(size=4))
    fig_sc.update_layout(
        paper_bgcolor="white", plot_bgcolor="#f9f9f9",
        margin=dict(l=10,r=10,t=10,b=10), legend_title_text="", height=320,
    )
    st.plotly_chart(fig_sc, use_container_width=True)

with col6:
    st.markdown("#### ADR Distribution by Demand Level")
    st.caption("Price spread (£) for Normal vs High demand bookings.")
    df2 = df.copy()
    df2["Demand"] = df2["demand_label"].map({1:"High Demand",0:"Normal Demand"})
    fig_box = px.box(
        df2, x="Demand", y="adr", color="Demand", points=False,
        color_discrete_map={"High Demand":"#E67E22","Normal Demand":"#3498DB"},
        labels={"adr":"Price (£)","Demand":""},
    )
    fig_box.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10,r=10,t=10,b=10), showlegend=False,
        height=320, yaxis=dict(range=[0,100]),
    )
    st.plotly_chart(fig_box, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Strip plot ───────────────────────────────────────────────────────────────
st.markdown("#### Data Density: Lead Time vs Demand (Strip Plot)")
st.caption("Visualising advance booking days. Sampled to 500 points for UI performance.")
strip = df.sample(500, random_state=7).copy()
strip["Demand"] = strip["demand_label"].map(
    {1:"High Demand\n(Restock Required)", 0:"Normal/Low Demand"}
)
fig_strip = px.strip(
    strip, x="Demand", y="lead_time", color="Demand", stripmode="overlay",
    color_discrete_map={
        "High Demand\n(Restock Required)": "#E67E22",
        "Normal/Low Demand":               "#3498DB",
    },
    labels={"lead_time":"Lead Time (Days)","Demand":""},
)
fig_strip.update_traces(marker=dict(size=4, opacity=0.65))
fig_strip.update_layout(
    paper_bgcolor="white", plot_bgcolor="#f9f9f9",
    margin=dict(l=10,r=10,t=10,b=10), showlegend=False,
    height=350, yaxis=dict(range=[0,500]),
)
st.plotly_chart(fig_strip, use_container_width=True)

# ── Energy by Month ───────────────────────────────────────────────────────────
st.markdown("#### Monthly Energy Consumption Estimate")
st.caption("Total predicted energy (kWh) per arrival month across all bookings.")
energy_month = (
    df.groupby(["arrival_date_month","month_order"])["energy_kwh"]
    .sum().reset_index().sort_values("month_order")
)
fig_en = px.bar(
    energy_month, x="arrival_date_month", y="energy_kwh",
    color="energy_kwh", color_continuous_scale="Teal",
    category_orders={"arrival_date_month": MONTH_ORDER},
    labels={"arrival_date_month":"Month","energy_kwh":"Total kWh"},
)
fig_en.update_layout(
    paper_bgcolor="white", plot_bgcolor="white",
    margin=dict(l=10,r=10,t=10,b=10), coloraxis_showscale=False,
    xaxis_tickangle=-30, height=300,
)
st.plotly_chart(fig_en, use_container_width=True)

inject_footer()
