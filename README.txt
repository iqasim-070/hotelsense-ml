╔══════════════════════════════════════════════════════════════════╗
║              HotelSense — Hotel Demand & Energy Intelligence     ║
║              cs447 Machine Learning                              ║
╚══════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PROJECT OBJECTIVE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HotelSense is an intelligent decision support system designed to help
hotel operators predict booking demand and estimate energy consumption.

Two datasets are integrated:
  1. Hotel Booking Dataset (119,390 records) — used to train machine
     learning models that classify whether an incoming booking indicates
     HIGH DEMAND or NORMAL DEMAND.

  2. Holiday Calendar Dataset — used to flag public holiday dates and
     apply an energy-usage multiplier (×1.25) to account for elevated
     guest activity during holiday periods.

The system combines both models using the formula:
  Energy (kWh) = Base Rate × Guests × Stay Length × Holiday Multiplier
                 × Season Multiplier

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TOOLS AND TECHNOLOGIES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  - Python 3.9+
  - Streamlit 1.32+ (web UI framework)
  - scikit-learn (Random Forest, Logistic Regression)
  - XGBoost (gradient boosting classifier)
  - SHAP (model explainability)
  - Plotly (interactive visualisations)
  - Pandas / NumPy (data processing)
  - Joblib (model serialisation)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INSTALLATION STEPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  1. Ensure Python 3.9 or higher is installed.

  2. (macOS only) Install OpenMP for XGBoost:
       brew install libomp

  3. Create and activate a virtual environment:
       python3 -m venv .venv
       source .venv/bin/activate        # macOS/Linux
       .venv\Scripts\activate           # Windows

  4. Install dependencies:
       pip install -r requirements.txt

  5. Train the models (run once — takes ~2-3 minutes):
       python data_prep.py

  6. Launch the application:
       streamlit run app.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXECUTION COMMAND
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  streamlit run app.py

  The app will open automatically at: http://localhost:8501

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
APPLICATION PAGES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Home & Instructions   — Project overview, usage guide, Gantt chart
  Demand Forecaster     — Single entry and batch demand/energy prediction
  Hotel Analytics       — Interactive dashboard: maps, charts, trends
  Model Evaluation      — Confusion matrix, SHAP, classification report

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INPUTS AND OUTPUTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Single Prediction Inputs:
    - Hotel type (City Hotel / Resort Hotel)
    - Arrival month
    - Number of adults
    - Weekend and weekday night count
    - Average daily rate (£)
    - Lead time (days booked in advance)
    - Meal plan, market segment
    - Holiday flag

  Outputs:
    - Demand Level: High Demand or Normal Demand
    - Prediction Confidence (%)
    - Global Model Accuracy (%)
    - Business Recommendation (text)
    - Estimated Energy Consumption (kWh)

  Batch Prediction:
    - Upload: CSV with the same columns as above
    - Download: Results CSV with demand label, confidence, energy estimate

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATASETS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Hotel Booking Demand:
  https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

  Power Laws — Energy Consumption Holidays:
  https://www.kaggle.com/c/power-laws-forecasting-energy-consumption/data

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AUTHOR
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Qasim Hussain
  cs447 Machine Learning
