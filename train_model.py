import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import cross_val_score, train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import StackingRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, r2_score
import optuna
import joblib

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Load data
df = pd.read_csv("challenging_insurance_dataset_regression.csv")
df.drop(columns=["customer_id"], inplace=True)

# --- Feature Engineering ---
def add_features(X):
    X = X.copy()
    X["km_per_year"] = X["no_of_kilometers_run"] / (X["vehicle_age_years"] + 0.5)
    X["claims_per_year"] = X["number_of_claims"] / (X["vehicle_age_years"] + 0.5)
    X["claims_per_km"] = X["number_of_claims"] / (X["no_of_kilometers_run"] + 1)
    X["age_x_claims"] = X["vehicle_age_years"] * X["number_of_claims"]
    X["log_km"] = np.log1p(X["no_of_kilometers_run"])
    X["age_squared"] = X["vehicle_age_years"] ** 2
    return X

df_feat = add_features(df.drop(columns=["insurance_premium"]))
feature_cols = df_feat.columns.tolist()

X = add_features(df.drop(columns=["insurance_premium"]))
y = df["insurance_premium"]

num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

print(f"Numeric features ({len(num_cols)}): {num_cols}")
print(f"Categorical features ({len(cat_cols)}): {cat_cols}")
print(f"Target: insurance_premium  |  Samples: {len(y)}")
print(f"Missing values:\n{X.isnull().sum()}\n")

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols),
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Optuna hyperparameter tuning for XGBoost ---
print("Tuning XGBoost with Optuna (50 trials)...")
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", XGBRegressor(**params, random_state=42, n_jobs=-1)),
    ])
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error")
    return -scores.mean()

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=50)
best_xgb_params = study.best_params
print(f"Best XGBoost CV RMSE: {study.best_value:.2f}")

# --- Build Stacking Ensemble ---
xgb = XGBRegressor(**best_xgb_params, random_state=42, n_jobs=-1)

lgbm = LGBMRegressor(
    n_estimators=800, max_depth=7, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0,
    reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1,
)

gbr = GradientBoostingRegressor(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.8, random_state=42,
)

stacking = StackingRegressor(
    estimators=[("xgb", xgb), ("lgbm", lgbm), ("gbr", gbr)],
    final_estimator=Ridge(alpha=1.0),
    cv=5, n_jobs=-1,
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", stacking),
])

# Cross-validation RMSE
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error")
print(f"\nStacking CV RMSE (5-fold): {-cv_scores.mean():.2f} (+/- {cv_scores.std():.2f})")

# Fit final model
model.fit(X_train, y_train)

# Evaluate on test set
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"Test RMSE: {rmse:.2f}  (was 273.75)")
print(f"Test R²:   {r2:.4f}")

# Save model and metadata
joblib.dump(model, "model.joblib")
joblib.dump({"num_cols": num_cols, "cat_cols": cat_cols, "add_features": True}, "model_meta.joblib")
print("\nModel saved to model.joblib")
