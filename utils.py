"""Shared utilities: CSS injection, sidebar renderer, footer, model loaders."""
import streamlit as st
import joblib
from pathlib import Path

BASE  = Path(__file__).parent.resolve()   # HotelSense/
MODEL = BASE / "model"

MODEL_OPTIONS = ["Random Forest", "XGBoost", "Logistic Regression"]

MODEL_FILE_MAP = {
    "Random Forest":       "random_forest.pkl",
    "XGBoost":             "xgboost.pkl",
    "Logistic Regression": "logistic_regression.pkl",
}


def apply_base_styles():
    st.set_page_config(
        page_title="HotelSense: Hotel Demand & Energy Intelligence",
        page_icon="🏨",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }

    [data-testid="stSidebar"] { background: #1B2A3B; }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    [data-testid="stSidebar"] a { color: #5eb3f0 !important; }
    [data-testid="stSidebar"] hr { border-color: #2e4a63; }

    /* Selectbox inside sidebar — dark background, white text */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #2e4a63 !important;
        border-color: #3d6080 !important;
        border-radius: 6px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="select"] div {
        color: #ffffff !important;
    }
    /* Dropdown menu list */
    [data-baseweb="popover"] [data-baseweb="menu"] {
        background-color: #1B2A3B !important;
    }
    [data-baseweb="popover"] [role="option"] {
        background-color: #1B2A3B !important;
        color: #ffffff !important;
    }
    [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="popover"] [aria-selected="true"] {
        background-color: #2e4a63 !important;
        color: #ffffff !important;
    }

    [data-testid="metric-container"] {
        background: #f7f9fc;
        border: 1px solid #e4e9f0;
        border-radius: 10px;
        padding: 0.8rem 1rem;
    }
    [data-testid="metric-container"] label {
        color: #6b7a8d !important;
        font-size: 0.78rem !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-size: 1.7rem !important;
        font-weight: 700;
        color: #1B2A3B !important;
    }

    .stButton > button {
        background: #D94F3D; color: white; border: none;
        border-radius: 6px; font-weight: 600; padding: 0.55rem 1.4rem;
    }
    .stButton > button:hover { background: #b83e2e; }

    .result-high {
        background: #fff3cd; border-left: 5px solid #e6a817;
        padding: 0.8rem 1rem; border-radius: 6px;
        color: #7a4f00; font-weight: 600;
    }
    .result-normal {
        background: #d4edda; border-left: 5px solid #28a745;
        padding: 0.8rem 1rem; border-radius: 6px;
        color: #155724; font-weight: 600;
    }
    .result-energy {
        background: #e8f4f8; border-left: 5px solid #17a2b8;
        padding: 0.8rem 1rem; border-radius: 6px; color: #0c5460;
    }
    .info-box {
        background: #e8f0fe; border-left: 4px solid #4a90d9;
        padding: 0.7rem 1rem; border-radius: 6px;
        font-size: 0.88rem; color: #1B2A3B;
    }
    h2 { color: #1B2A3B; }
    h3 { color: #2d3e50; }

    /* Info box inside sidebar — force black text over the global white override */
    [data-testid="stSidebar"] .info-box,
    [data-testid="stSidebar"] .info-box * {
        color: #000000 !important;
    }
    </style>
    """, unsafe_allow_html=True)


def load_sidebar(active_page: str) -> str:
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding:1rem 0 0.5rem 0;'>
          <span style='font-size:1.8rem; font-weight:900;
                       letter-spacing:-1px; color:#ffffff;'>HotelSense</span><br>
          <span style='font-size:0.78rem; color:#aac4e0;
                       letter-spacing:0.08em;'>HOTEL & ENERGY INTELLIGENCE</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        pages = {
            "🏠  Home & Instructions": "Home",
            "🔮  Demand Forecaster":    "Forecaster",
            "📊  Hotel Analytics":      "Analytics",
            "🔬  Model Evaluation":     "Evaluation",
        }
        for label, key in pages.items():
            weight = "700" if key == active_page else "400"
            color  = "#5eb3f0" if key == active_page else "#cdd9e5"
            st.markdown(
                f"<div style='padding:0.35rem 0.5rem; font-size:0.92rem;"
                f"font-weight:{weight}; color:{color};'>{label}</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown(
            "<div style='font-size:0.72rem; font-weight:700;"
            "letter-spacing:0.1em; color:#aac4e0;'>ENGINE CONFIG</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div style='font-size:0.82rem; color:#cdd9e5;"
            "margin-bottom:0.3rem;'>Active AI Model</div>",
            unsafe_allow_html=True,
        )

        if "active_model" not in st.session_state:
            st.session_state["active_model"] = MODEL_OPTIONS[0]

        chosen = st.selectbox(
            "model_select",
            MODEL_OPTIONS,
            index=MODEL_OPTIONS.index(st.session_state["active_model"]),
            label_visibility="collapsed",
        )
        st.session_state["active_model"] = chosen

        st.markdown("""
        <div class="info-box" style='margin-top:0.6rem;'>
        Switching the model updates all predictions and metrics in real time.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(
            "<div style='font-size:0.72rem; font-weight:700;"
            "letter-spacing:0.1em; color:#aac4e0;'>RESOURCES</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "[Hotel Booking Dataset (Kaggle)](https://www.kaggle.com/datasets/"
            "jessemostipak/hotel-booking-demand)"
        )
        st.markdown(
            "[Energy Holidays Dataset (Kaggle)](https://www.kaggle.com/c/"
            "power-laws-forecasting-energy-consumption/data)"
        )

    return chosen


def inject_footer():
    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#8a9bae; font-size:0.8rem;"
        "padding:0.5rem 0;'>"
        "Designed &amp; Developed by <strong>Qasim Hussain</strong> &nbsp;|&nbsp; "
        "cs447 Machine Learning"
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(name: str):
    return joblib.load(MODEL / MODEL_FILE_MAP[name])


@st.cache_resource
def load_encoders():
    return joblib.load(MODEL / "encoders.pkl")


@st.cache_resource
def load_eval_results():
    return joblib.load(MODEL / "eval_results.pkl")


@st.cache_resource
def load_shap_data():
    return joblib.load(MODEL / "shap_data.pkl")


@st.cache_data
def load_clean_data():
    import pandas as pd
    return pd.read_csv(BASE / "data" / "clean_hotel_data.csv")
