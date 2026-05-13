import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# ------ 1. Load dataset ------- 
df = pd.read_csv("cleaned_car_details.csv")

# removing spaces from columns and convert into upper case
df.columns = df.columns.str.strip().str.upper()

# Drop columns
cols_to_drop = ["YEAR", "MODEL", "EMISSIONS", "HWY (L/100 KM)", "COMB (L/100 KM)", "COMB (MPG)"]
df = df.drop(columns = cols_to_drop)

# Converting string data into upper case
df = df.apply(lambda x: x.str.strip().str.upper() if x.dtype == "object" else x)

# Remove missing values
df = df.dropna()

print(f"Cleaned dataset shape: {df.shape}")

# --------- 2. Encode categorical data ---------

cat_cols = ["MAKE", "VEHICLE CLASS", "TRANSMISSION", "FUEL"]

encoders = {}

# Use label encoder on all categorical data

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

joblib.dump(encoders, "encoders.pkl")
print("Categorical data are encoded.")

# -------- 3. Train data and features assign and train model --------

y = df["FUEL CONSUMPTION"]
X = df.drop(columns = ["FUEL CONSUMPTION"])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state= 42)
print(f"Training Data : {X_train.shape}")
print(f"Testing Data : {X_test.shape}")

# Assign model and fit data into model
model = RandomForestRegressor(n_estimators= 100, random_state= 42, n_jobs=-1)

model.fit(X_train, y_train)

print("Model train successfully")

# ------- 4. Check model score and save ---------
# Prediction on unseen data
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f" Mean absolute error : {mae:.2f} L/100km")
print(f"R-squared score : {r2 * 100:.2f}%")

joblib.dump(model, "rf_model.pkl")
print("Model saved seccessfully.")
