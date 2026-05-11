"""HotelSense — Demand & Energy Forecaster"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import streamlit as st
import pandas as pd
import numpy as np
import io
from utils import (
    apply_base_styles, load_sidebar, inject_footer,
    load_model, load_encoders, load_eval_results,
)

apply_base_styles()
active_model = load_sidebar("Forecaster")

st.markdown(f"""
<h1 style='font-size:2.2rem; font-weight:800; color:#1B2A3B; margin-bottom:0.2rem;'>
HotelSense: Demand Forecaster
</h1>
<p style='color:#6b7a8d; margin-top:0;'>
Powered by <strong>{active_model}</strong> — predict occupancy demand and estimate energy usage.
</p>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
MONTH_MAP = {
    "January":1,"February":2,"March":3,"April":4,
    "May":5,"June":6,"July":7,"August":8,
    "September":9,"October":10,"November":11,"December":12,
}
SEASON_MAP = {
    1:"Winter",2:"Winter",3:"Spring",4:"Spring",
    5:"Spring",6:"Summer",7:"Summer",8:"Summer",
    9:"Autumn",10:"Autumn",11:"Autumn",12:"Winter",
}
MARKET_OPTIONS = [
    "Online TA","Offline TA/TO","Direct","Corporate",
    "Complementary","Groups","Aviation",
]
MEAL_OPTIONS  = ["BB","HB","FB","SC","Undefined"]
BASE_KWH      = {"City Hotel":12.0, "Resort Hotel":18.0}
SEASON_MULT   = {"Summer":1.15,"Winter":1.20,"Spring":1.0,"Autumn":1.05}


def build_row(enc, hotel, month_name, adults, total_stay,
              lead_time, adr, meal, market, is_holiday,
              weekend_nights, week_nights):
    month_num  = MONTH_MAP[month_name]
    season     = SEASON_MAP[month_num]
    hotel_enc  = 1 if hotel == "City Hotel" else 0

    top_countries = enc["top_countries"]

    def safe_enc(le, val):
        try:    return int(le.transform([val])[0])
        except: return 0

    meal_enc   = safe_enc(enc["le_meal"],    meal)
    market_enc = safe_enc(enc["le_market"],  market)
    country_enc= safe_enc(enc["le_country"], "GBR")
    channel_enc= safe_enc(enc["le_channel"], "TA/TO")
    season_enc = safe_enc(enc["le_season"],  season)
    room_enc   = 0

    row = pd.DataFrame([{
        "hotel_enc":   hotel_enc,    "month_num":  month_num,
        "adults":      float(adults),"total_stay": float(total_stay),
        "lead_time":   float(lead_time), "adr": float(adr),
        "meal_enc":    meal_enc,     "market_enc": market_enc,
        "country_enc": country_enc,  "channel_enc":channel_enc,
        "season_enc":  season_enc,   "room_enc":   room_enc,
        "is_holiday":  int(is_holiday),
        "total_of_special_requests": 0,
        "stays_in_weekend_nights":   int(weekend_nights),
        "stays_in_week_nights":      int(week_nights),
    }])
    row[enc["scale_cols"]] = enc["scaler"].transform(row[enc["scale_cols"]])
    return row[enc["features"]], month_num, season


def estimate_energy(hotel, guests, stay, is_holiday, season):
    base = BASE_KWH.get(hotel, 15.0)
    return round(
        base * guests * stay
        * (1.25 if is_holiday else 1.0)
        * SEASON_MULT.get(season, 1.0),
        1,
    )


# ═══════════════════════════════════════════════════════════════════════════
# SINGLE ENTRY PREDICTION
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("### Single Entry Prediction")

with st.expander("Booking & Property Details", expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        hotel_type    = st.selectbox("Hotel Type", ["City Hotel","Resort Hotel"])
        arrival_month = st.selectbox("Arrival Month", list(MONTH_MAP.keys()))
        adults        = st.number_input("Number of Adults", 1, 10, 2)
        meal          = st.selectbox("Meal Plan", MEAL_OPTIONS)
        market        = st.selectbox("Market Segment", MARKET_OPTIONS)
    with c2:
        weekend_nights = st.slider("Weekend Nights", 0, 7, 1)
        week_nights    = st.slider("Weekday Nights", 0, 14, 2)
        adr            = st.number_input("Average Daily Rate (£)", 0.0, 500.0, 75.0, 1.0)
        lead_time      = st.number_input("Lead Time (days in advance)", 0, 700, 30)
        is_holiday     = st.checkbox("Arrival falls on / near a public holiday")

total_stay = weekend_nights + week_nights

if st.button("Forecast Demand & Energy", type="primary"):
    enc   = load_encoders()
    model = load_model(active_model)

    X_row, month_num, season = build_row(
        enc, hotel_type, arrival_month, adults, total_stay,
        lead_time, adr, meal, market, is_holiday,
        weekend_nights, week_nights,
    )

    pred       = model.predict(X_row)[0]
    prob       = model.predict_proba(X_row)[0]
    confidence = round(max(prob) * 100, 1)
    energy_est = estimate_energy(hotel_type, adults, total_stay, is_holiday, season)
    global_acc = load_eval_results()[active_model]["accuracy"]

    st.markdown("---")
    st.markdown("### Inventory Assessment Result:")

    if pred == 1:
        st.markdown(f"""
        <div class="result-high">
        ⚠️ HIGH DEMAND: {hotel_type} arrival in {arrival_month} is projected to face
        elevated occupancy. Increase staffing levels and prepare energy reserves.
        </div>""", unsafe_allow_html=True)
        rec = (
            "Pre-book additional energy capacity and ensure housekeeping and F&B teams "
            "are fully staffed. Consider dynamic pricing to optimise revenue during this peak period."
        )
    else:
        st.markdown(f"""
        <div class="result-normal">
        ✅ NORMAL DEMAND: {hotel_type} arrival in {arrival_month} is projected to follow
        standard occupancy velocity. Maintain baseline inventory levels.
        </div>""", unsafe_allow_html=True)
        rec = (
            "Proceed with standard Just-In-Time (JIT) inventory management. "
            "Avoid over-purchasing to protect working capital. "
            "Monitor real-time bookings for any unexpected spikes."
        )

    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    m1.metric("Dynamic Prediction Confidence", f"{confidence}%")
    m2.metric("Global Model Accuracy",          f"{global_acc}%")

    st.markdown("#### Business Recommendation")
    st.info(rec)

    st.markdown(f"""
    <div class="result-energy">
    ⚡ <strong>Estimated Energy Consumption:</strong> {energy_est:,} kWh<br>
    <small>Based on {adults} guest(s) × {total_stay} night(s) × hotel type factor
    {'× holiday multiplier (×1.25)' if is_holiday else ''}</small>
    </div>""", unsafe_allow_html=True)

    if is_holiday:
        st.caption(
            "Holiday adjustment applied: energy estimate increased by 25% to account "
            "for elevated guest activity during public holiday periods."
        )

st.divider()

# ═══════════════════════════════════════════════════════════════════════════
# BATCH PREDICTION
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("### Batch Prediction")
st.write(
    "Upload a CSV file with booking details to predict demand and estimate energy "
    "for multiple records at once."
)
st.markdown("""
<div class="info-box">
<strong>Required CSV columns:</strong>
<code>hotel, arrival_date_month, adults, stays_in_weekend_nights,
stays_in_week_nights, adr, lead_time, meal, market_segment, is_holiday</code>
<br><br>A sample file is in <code>data/sample_batch.csv</code>.
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv"])

if uploaded:
    batch_df = pd.read_csv(uploaded)
    st.write(f"Loaded {len(batch_df):,} rows — preview:")
    st.dataframe(batch_df.head(5), use_container_width=True)

    if st.button("Run Batch Forecast", type="primary"):
        enc   = load_encoders()
        model = load_model(active_model)
        preds, confs, energies = [], [], []

        for _, row in batch_df.iterrows():
            try:
                hotel_r  = str(row.get("hotel","City Hotel"))
                month_r  = str(row.get("arrival_date_month","January"))
                adults_r = float(row.get("adults", 2))
                wknd_r   = int(row.get("stays_in_weekend_nights", 1))
                wkdy_r   = int(row.get("stays_in_week_nights", 2))
                adr_r    = float(row.get("adr", 75))
                lead_r   = float(row.get("lead_time", 30))
                meal_r   = str(row.get("meal","BB"))
                mkt_r    = str(row.get("market_segment","Online TA"))
                hol_r    = bool(int(row.get("is_holiday",0)))
                stay_r   = wknd_r + wkdy_r

                X_r, _, seas = build_row(
                    enc, hotel_r, month_r, adults_r, stay_r,
                    lead_r, adr_r, meal_r, mkt_r, hol_r, wknd_r, wkdy_r,
                )
                p  = model.predict(X_r)[0]
                pr = model.predict_proba(X_r)[0]
                preds.append("High Demand" if p == 1 else "Normal Demand")
                confs.append(round(max(pr)*100, 1))
                energies.append(estimate_energy(hotel_r, adults_r, stay_r, hol_r, seas))
            except Exception as e:
                preds.append("Error")
                confs.append(0.0)
                energies.append(0.0)

        batch_df["Demand Prediction"] = preds
        batch_df["Confidence (%)"]    = confs
        batch_df["Energy Est. (kWh)"] = energies

        st.success(f"Batch forecast complete — {len(batch_df):,} bookings processed.")
        st.dataframe(batch_df, use_container_width=True)

        buf = io.StringIO()
        batch_df.to_csv(buf, index=False)
        st.download_button(
            "Download Results as CSV",
            data=buf.getvalue(),
            file_name="hotelsense_batch_results.csv",
            mime="text/csv",
        )

inject_footer()
