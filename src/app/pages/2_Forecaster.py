import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import io

sys.path.append(str(Path(__file__).parent.parent.parent.resolve()))
from app.utils import (
    apply_base_styles, load_sidebar, inject_footer,
    load_model, load_encoders,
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
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

MARKET_OPTIONS = [
    "Online TA", "Offline TA/TO", "Direct",
    "Corporate", "Complementary", "Groups", "Aviation",
]

CHANNEL_OPTIONS = [
    "TA/TO", "Direct", "Corporate", "GDS", "Undefined",
]

MEAL_OPTIONS = ["BB", "HB", "FB", "SC", "Undefined"]

SEASON_MAP = {
    1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
    5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn", 12: "Winter",
}

BASE_KWH = {"City Hotel": 12.0, "Resort Hotel": 18.0}
SEASON_MULT = {"Summer": 1.15, "Winter": 1.20, "Spring": 1.0, "Autumn": 1.05}


def build_feature_row(enc, hotel, month_name, adults, total_stay,
                      lead_time, adr, meal, market, country,
                      channel, is_holiday, special_requests,
                      weekend_nights, week_nights):
    """Encode one row of user input into model-ready format."""
    from sklearn.preprocessing import StandardScaler

    month_num   = MONTH_MAP[month_name]
    season      = SEASON_MAP[month_num]
    hotel_enc   = 1 if hotel == "City Hotel" else 0

    top_countries = enc["top_countries"]
    country_grp   = country if country in top_countries else "Other"

    def safe_encode(le, val, fallback=0):
        try:
            return int(le.transform([val])[0])
        except Exception:
            return fallback

    meal_enc    = safe_encode(enc["le_meal"],    meal)
    market_enc  = safe_encode(enc["le_market"],  market)
    country_enc = safe_encode(enc["le_country"], country_grp)
    channel_enc = safe_encode(enc["le_channel"], channel)
    season_enc  = safe_encode(enc["le_season"],  season)
    room_enc    = 0  # unknown at prediction time — use mode (C=0)

    row_raw = pd.DataFrame([{
        "hotel_enc":   hotel_enc,
        "month_num":   month_num,
        "adults":      float(adults),
        "total_stay":  float(total_stay),
        "lead_time":   float(lead_time),
        "adr":         float(adr),
        "meal_enc":    meal_enc,
        "market_enc":  market_enc,
        "country_enc": country_enc,
        "channel_enc": channel_enc,
        "season_enc":  season_enc,
        "room_enc":    room_enc,
        "is_holiday":  int(is_holiday),
        "total_of_special_requests": int(special_requests),
        "stays_in_weekend_nights":   int(weekend_nights),
        "stays_in_week_nights":      int(week_nights),
    }])

    scaler     = enc["scaler"]
    scale_cols = enc["scale_cols"]
    row_raw[scale_cols] = scaler.transform(row_raw[scale_cols])

    return row_raw[enc["features"]], month_num, season


def estimate_energy(hotel, total_guests, total_stay, is_holiday, season):
    base      = BASE_KWH.get(hotel, 15.0)
    hol_mult  = 1.25 if is_holiday else 1.0
    s_mult    = SEASON_MULT.get(season, 1.0)
    return round(base * total_guests * total_stay * hol_mult * s_mult, 1)


# ═══════════════════════════════════════════════════════════════════════════
# SINGLE ENTRY PREDICTION
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("### Single Entry Prediction")
st.markdown('<a name="single"></a>', unsafe_allow_html=True)

with st.expander("Booking & Property Details", expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        hotel_type   = st.selectbox("Hotel Type", ["City Hotel", "Resort Hotel"])
        arrival_month= st.selectbox("Arrival Month", list(MONTH_MAP.keys()))
        adults       = st.number_input("Number of Adults", min_value=1, max_value=10, value=2)
        meal         = st.selectbox("Meal Plan", MEAL_OPTIONS)
        market       = st.selectbox("Market Segment", MARKET_OPTIONS)
    with c2:
        weekend_nights = st.slider("Weekend Nights", 0, 7, 1)
        week_nights    = st.slider("Weekday Nights", 0, 14, 2)
        adr            = st.number_input("Average Daily Rate (£)", min_value=0.0,
                                         max_value=500.0, value=75.0, step=1.0)
        lead_time      = st.number_input("Lead Time (days booked in advance)",
                                         min_value=0, max_value=700, value=30)
        is_holiday_flg = st.checkbox("Arrival falls on / near a public holiday")

total_stay      = weekend_nights + week_nights
special_req     = 0
country_input   = "GBR"
channel_input   = "TA/TO"

if st.button("Forecast Demand & Energy", type="primary"):
    enc   = load_encoders()
    model = load_model(active_model)

    X_row, month_num, season = build_feature_row(
        enc, hotel_type, arrival_month, adults, total_stay,
        lead_time, adr, meal, market, country_input, channel_input,
        is_holiday_flg, special_req, weekend_nights, week_nights,
    )

    pred      = model.predict(X_row)[0]
    prob      = model.predict_proba(X_row)[0]
    confidence= round(max(prob) * 100, 1)

    total_guests = adults  # conservative estimate
    energy_est   = estimate_energy(hotel_type, total_guests, total_stay,
                                   is_holiday_flg, season)

    from app.utils import load_eval_results
    eval_res     = load_eval_results()
    global_acc   = eval_res[active_model]["accuracy"]

    st.markdown("---")
    st.markdown("### Inventory Assessment Result:")

    if pred == 1:
        st.markdown(f"""
        <div class="result-high">
        ⚠️ HIGH DEMAND: {hotel_type} arrival in {arrival_month} is projected to face
        elevated occupancy. Increase staffing levels and prepare energy reserves.
        </div>
        """, unsafe_allow_html=True)
        recommendation = (
            "Pre-book additional energy capacity and ensure housekeeping and F&B teams "
            "are fully staffed. Consider dynamic pricing to optimise revenue during this "
            "peak period."
        )
    else:
        st.markdown(f"""
        <div class="result-normal">
        ✅ NORMAL DEMAND: {hotel_type} arrival in {arrival_month} is projected to follow
        standard occupancy velocity. Maintain baseline inventory levels.
        </div>
        """, unsafe_allow_html=True)
        recommendation = (
            "Proceed with standard Just-In-Time (JIT) inventory management. "
            "Avoid over-purchasing to protect working capital. "
            "Monitor real-time bookings for any unexpected spikes."
        )

    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    m1.metric("Dynamic Prediction Confidence", f"{confidence}%")
    m2.metric("Global Model Accuracy",         f"{global_acc}%")

    st.markdown("#### Business Recommendation")
    st.info(recommendation)

    st.markdown(f"""
    <div class="result-energy">
    ⚡ <strong>Estimated Energy Consumption:</strong> {energy_est:,} kWh<br>
    <small>Based on {adults} guest(s) × {total_stay} night(s) × hotel type factor
    {'× holiday multiplier (×1.25)' if is_holiday_flg else ''}</small>
    </div>
    """, unsafe_allow_html=True)

    if is_holiday_flg:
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
stays_in_week_nights, adr, lead_time, meal, market_segment,
distribution_channel, country, is_holiday</code>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv"])

if uploaded:
    batch_df = pd.read_csv(uploaded)
    st.write(f"Loaded {len(batch_df):,} rows. Preview:")
    st.dataframe(batch_df.head(5), use_container_width=True)

    if st.button("Run Batch Forecast", type="primary"):
        enc   = load_encoders()
        model = load_model(active_model)

        preds, confs, energies = [], [], []

        for _, row in batch_df.iterrows():
            try:
                hotel_r   = str(row.get("hotel", "City Hotel"))
                month_r   = str(row.get("arrival_date_month", "January"))
                adults_r  = float(row.get("adults", 2))
                wknd_r    = int(row.get("stays_in_weekend_nights", 1))
                wkdy_r    = int(row.get("stays_in_week_nights", 2))
                adr_r     = float(row.get("adr", 75))
                lead_r    = float(row.get("lead_time", 30))
                meal_r    = str(row.get("meal", "BB"))
                mkt_r     = str(row.get("market_segment", "Online TA"))
                cntry_r   = str(row.get("country", "GBR"))
                chan_r    = str(row.get("distribution_channel", "TA/TO"))
                hol_r     = bool(int(row.get("is_holiday", 0)))
                stay_r    = wknd_r + wkdy_r

                X_r, m_num, seas = build_feature_row(
                    enc, hotel_r, month_r, adults_r, stay_r,
                    lead_r, adr_r, meal_r, mkt_r, cntry_r,
                    chan_r, hol_r, 0, wknd_r, wkdy_r,
                )
                p   = model.predict(X_r)[0]
                pr  = model.predict_proba(X_r)[0]
                eng = estimate_energy(hotel_r, adults_r, stay_r, hol_r, seas)
                preds.append("High Demand" if p == 1 else "Normal Demand")
                confs.append(round(max(pr) * 100, 1))
                energies.append(eng)
            except Exception:
                preds.append("Error")
                confs.append(0.0)
                energies.append(0.0)

        batch_df["Demand Prediction"] = preds
        batch_df["Confidence (%)"]    = confs
        batch_df["Energy Est. (kWh)"] = energies

        st.success(f"Batch forecast complete for {len(batch_df):,} bookings.")
        st.dataframe(batch_df, use_container_width=True)

        csv_buf = io.StringIO()
        batch_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="Download Results as CSV",
            data=csv_buf.getvalue(),
            file_name="hotelsense_batch_results.csv",
            mime="text/csv",
        )

inject_footer()
