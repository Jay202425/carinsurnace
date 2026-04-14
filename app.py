import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Page config
st.set_page_config(page_title="Insurance Premium Predictor", layout="wide")
st.title("🏠 Insurance Premium Prediction")

# Feature engineering (must match train_model.py)
def add_features(X):
    X = X.copy()
    X["km_per_year"] = X["no_of_kilometers_run"] / (X["vehicle_age_years"] + 0.5)
    X["claims_per_year"] = X["number_of_claims"] / (X["vehicle_age_years"] + 0.5)
    X["claims_per_km"] = X["number_of_claims"] / (X["no_of_kilometers_run"] + 1)
    X["age_x_claims"] = X["vehicle_age_years"] * X["number_of_claims"]
    X["log_km"] = np.log1p(X["no_of_kilometers_run"])
    X["age_squared"] = X["vehicle_age_years"] ** 2
    return X

# Load model and metadata
model = joblib.load("model.joblib")
meta = joblib.load("model_meta.joblib")
df = pd.read_csv("challenging_insurance_dataset_regression.csv").drop(columns=["customer_id"])

X_raw = df.drop(columns=["insurance_premium"])
X = add_features(X_raw)
y = df["insurance_premium"]

# --- Sidebar: Predict ---
st.sidebar.header("Predict New Premium")

vehicle_age = st.sidebar.slider("Vehicle Age (years)", 0.0, 20.0, 5.0, 0.1)
vehicle_type = st.sidebar.selectbox("Vehicle Type", sorted(X_raw["vehicle_type"].dropna().unique()))
kilometers = st.sidebar.number_input("Kilometers Run", min_value=0, max_value=200000, value=30000, step=1000)
claims = st.sidebar.number_input("Number of Claims", min_value=0, max_value=20, value=1, step=1)
region = st.sidebar.selectbox("Region", sorted(X_raw["region"].dropna().unique()))

if st.sidebar.button("Predict Premium", type="primary"):
    input_df = pd.DataFrame([{
        "vehicle_age_years": vehicle_age,
        "vehicle_type": vehicle_type,
        "no_of_kilometers_run": kilometers,
        "number_of_claims": claims,
        "region": region,
    }])
    input_df = add_features(input_df)
    prediction = model.predict(input_df)[0]
    st.sidebar.success(f"Predicted Premium: **${prediction:,.2f}**")

# --- Main area: Model Performance ---
tab1, tab2, tab3 = st.tabs(["Model Performance", "Data Explorer", "Feature Importance"])

with tab1:
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)

    col1, col2, col3 = st.columns(3)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    col1.metric("RMSE", f"{rmse:.2f}")
    col2.metric("R² Score", f"{r2_score(y_test, y_pred):.4f}")
    col3.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.2f}")

    st.subheader("Actual vs Predicted")
    chart_df = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
    st.scatter_chart(chart_df, x="Actual", y="Predicted")

    st.subheader("Residuals Distribution")
    residuals = y_test.values - y_pred
    st.bar_chart(pd.cut(residuals, bins=30).value_counts().sort_index().rename("Count"))

with tab2:
    st.subheader("Dataset Overview")
    st.dataframe(df.describe(), use_container_width=True)
    st.subheader("Sample Data")
    st.dataframe(df.head(50), use_container_width=True)

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        st.bar_chart(missing)
    else:
        st.info("No missing values")

with tab3:
    st.subheader("Feature Importance (Stacking Ensemble)")
    st.info("The model uses a Stacking Ensemble (XGBoost + LightGBM + GBR → Ridge). "
            "Individual base-learner importances are shown below from the XGBoost component.")
    regressor = model.named_steps["regressor"]
    xgb_model = regressor.estimators_[0]  # XGBoost base estimator
    preprocessor = model.named_steps["preprocessor"]
    feature_names = (
        meta["num_cols"]
        + list(preprocessor.named_transformers_["cat"]
               .named_steps["encoder"]
               .get_feature_names_out(meta["cat_cols"]))
    )
    importances = xgb_model.feature_importances_
    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=False)
    st.bar_chart(imp_df.set_index("Feature"))
