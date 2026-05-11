"""
HotelSense — Data Preparation & Model Training
Run this once to produce all .pkl files in model/
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
DATA  = BASE / "data"
MODEL = BASE / "model"
MODEL.mkdir(exist_ok=True)

MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

TOP_COUNTRIES = 20


def load_holidays():
    df = pd.read_csv(DATA / "holidays.csv", sep=";", parse_dates=["Date"])
    return set(df["Date"].dt.date)


def load_and_clean(holiday_dates):
    print("Loading hotel_booking.csv …")
    df = pd.read_csv(DATA / "hotel_booking.csv")

    # Drop PII and cancelled bookings
    df = df[df["is_canceled"] == 0].copy()
    df.drop(columns=["name", "email", "phone-number", "credit_card",
                     "is_canceled", "reservation_status",
                     "reservation_status_date", "agent", "company"],
            errors="ignore", inplace=True)

    # Fix children NaN
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"]  = df["country"].fillna("Unknown")

    # Derived features
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["total_stay"]   = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["month_num"]    = df["arrival_date_month"].map(MONTH_MAP)

    # Drop rows with zero stay or zero guests
    df = df[(df["total_stay"] > 0) & (df["total_guests"] > 0)]

    # Season
    def season(m):
        if m in (12, 1, 2):  return "Winter"
        if m in (3, 4, 5):   return "Spring"
        if m in (6, 7, 8):   return "Summer"
        return "Autumn"
    df["season"] = df["month_num"].apply(season)

    # Holiday flag: build arrival date then check
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-" +
        df["month_num"].astype(str).str.zfill(2) + "-" +
        df["arrival_date_day_of_month"].astype(str).str.zfill(2),
        errors="coerce"
    )
    df["is_holiday"] = df["arrival_date"].dt.date.isin(holiday_dates).astype(int)

    # Target: High Demand = top 25% total_guests within each month
    threshold = df.groupby("month_num")["total_guests"].transform(
        lambda x: x.quantile(0.75)
    )
    df["demand_label"] = (df["total_guests"] >= threshold).astype(int)

    # Energy target (synthetic, justified by occupancy model)
    # Base kWh per guest-night: city hotel ~12, resort ~18
    base_kwh = df["hotel"].map({"City Hotel": 12.0, "Resort Hotel": 18.0}).fillna(15.0)
    holiday_mult = df["is_holiday"].map({1: 1.25, 0: 1.0})
    season_mult  = df["season"].map(
        {"Summer": 1.15, "Winter": 1.20, "Spring": 1.0, "Autumn": 1.05}
    )
    df["energy_kwh"] = (
        base_kwh * df["total_guests"] * df["total_stay"]
        * holiday_mult * season_mult
    ).round(1)

    print(f"  Cleaned rows: {len(df):,}  |  High-demand share: "
          f"{df['demand_label'].mean()*100:.1f}%")
    return df


def encode_features(df):
    """Encode categoricals, return (X, y_demand, y_energy, artifacts)."""
    # Encode hotel
    df["hotel_enc"] = (df["hotel"] == "City Hotel").astype(int)

    # Top-N countries
    top_countries = (
        df["country"].value_counts().head(TOP_COUNTRIES).index.tolist()
    )
    df["country_grouped"] = df["country"].where(
        df["country"].isin(top_countries), other="Other"
    )

    # Label-encode categoricals
    le_meal     = LabelEncoder()
    le_market   = LabelEncoder()
    le_country  = LabelEncoder()
    le_channel  = LabelEncoder()
    le_season   = LabelEncoder()
    le_room     = LabelEncoder()

    df["meal_enc"]     = le_meal.fit_transform(df["meal"].astype(str))
    df["market_enc"]   = le_market.fit_transform(df["market_segment"].astype(str))
    df["country_enc"]  = le_country.fit_transform(df["country_grouped"].astype(str))
    df["channel_enc"]  = le_channel.fit_transform(df["distribution_channel"].astype(str))
    df["season_enc"]   = le_season.fit_transform(df["season"].astype(str))
    df["room_enc"]     = le_room.fit_transform(df["reserved_room_type"].astype(str))

    features = [
        "hotel_enc", "month_num", "adults", "total_stay",
        "lead_time", "adr", "meal_enc", "market_enc",
        "country_enc", "channel_enc", "season_enc", "room_enc",
        "is_holiday", "total_of_special_requests",
        "stays_in_weekend_nights", "stays_in_week_nights",
    ]

    X = df[features].copy()

    # Scale continuous columns
    scale_cols = ["lead_time", "adr", "total_stay", "adults"]
    scaler = StandardScaler()
    X[scale_cols] = scaler.fit_transform(X[scale_cols])

    y_demand = df["demand_label"]
    y_energy = df["energy_kwh"]

    encoders = {
        "le_meal": le_meal,
        "le_market": le_market,
        "le_country": le_country,
        "le_channel": le_channel,
        "le_season": le_season,
        "le_room": le_room,
        "scaler": scaler,
        "top_countries": top_countries,
        "features": features,
        "scale_cols": scale_cols,
    }

    return X, y_demand, y_energy, encoders


def train_models(X_train, y_train):
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            random_state=42, eval_metric="logloss", verbosity=0
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=500, random_state=42
        ),
    }
    trained = {}
    for name, m in models.items():
        print(f"  Training {name} …")
        m.fit(X_train, y_train)
        trained[name] = m
    return trained


def evaluate_models(trained, X_test, y_test):
    results = {}
    for name, m in trained.items():
        y_pred = m.predict(X_test)
        y_prob = m.predict_proba(X_test)[:, 1]
        results[name] = {
            "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(
                y_test, y_pred, output_dict=True
            ),
            "y_test": y_test.tolist(),
            "y_pred": y_pred.tolist(),
            "y_prob": y_prob.tolist(),
        }
        print(f"  {name}: {results[name]['accuracy']}% accuracy")
    return results


def compute_shap(rf_model, X_test_sample):
    print("  Computing SHAP values (Random Forest) …")
    explainer   = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_test_sample)
    # shap_values is list [class0, class1]; keep class1 (High Demand)
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values
    return sv, X_test_sample


def main():
    print("=== HotelSense: Data Preparation & Training ===\n")

    holidays = load_holidays()
    df = load_and_clean(holidays)

    # Keep a clean copy for analytics (save before encoding)
    analytics_cols = [
        "hotel", "arrival_date_month", "month_num", "country", "country_grouped"
        if "country_grouped" in df.columns else "country",
        "adr", "total_guests", "total_stay", "demand_label",
        "energy_kwh", "is_holiday", "season", "lead_time",
        "market_segment", "arrival_date_year",
    ]
    # country_grouped doesn't exist yet; will be added during encode
    analytics_save = df[[c for c in [
        "hotel", "arrival_date_month", "month_num", "country",
        "adr", "total_guests", "total_stay", "demand_label",
        "energy_kwh", "is_holiday", "season", "lead_time",
        "market_segment", "arrival_date_year",
    ] if c in df.columns]].copy()

    print("\nEncoding features …")
    X, y_demand, y_energy, encoders = encode_features(df)

    # Save analytics-ready CSV (with country_grouped from encode step)
    analytics_save["country_grouped"] = df["country_grouped"]
    analytics_save.to_csv(DATA / "clean_hotel_data.csv", index=False)
    print(f"  Saved clean_hotel_data.csv ({len(analytics_save):,} rows)")

    X_train, X_test, yd_train, yd_test = train_test_split(
        X, y_demand, test_size=0.2, random_state=42, stratify=y_demand
    )
    print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")

    print("\nTraining models …")
    trained = train_models(X_train, yd_train)

    print("\nEvaluating models …")
    eval_results = evaluate_models(trained, X_test, yd_test)

    # SHAP on a 500-row sample for speed
    shap_sample = X_test.sample(500, random_state=42)
    shap_vals, shap_X = compute_shap(trained["Random Forest"], shap_sample)

    print("\nSaving models …")
    for name, m in trained.items():
        fname = name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(m, MODEL / fname)
        print(f"  Saved model/{fname}")

    joblib.dump(encoders,     MODEL / "encoders.pkl")
    joblib.dump(eval_results, MODEL / "eval_results.pkl")
    joblib.dump({
        "shap_values": shap_vals,
        "shap_X":      shap_X,
        "feature_names": X.columns.tolist(),
    }, MODEL / "shap_data.pkl")

    print("\n=== Training complete! ===")
    for name, r in eval_results.items():
        print(f"  {name}: {r['accuracy']}%")


if __name__ == "__main__":
    main()
