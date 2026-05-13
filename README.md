# 🚗 Intelligent Car Fuel Consumption Predictor

A machine learning web application that predicts a car's fuel consumption (in L/100km) based on its specifications — built with **Python**, **Scikit-learn**, and **Streamlit**.

---

## 📌 Overview

This project trains a **Random Forest Regressor** on real-world car data and wraps it in an interactive Streamlit interface. Users select a car brand and model, review auto-filled specs, adjust parameters if needed, and get an instant fuel consumption estimate.

> **Model Performance:** R² Score — 94.15% &nbsp;|&nbsp; MAE — 0.58 L/100km

---

## ✨ Features

- **Smart car selector** — choose brand and model from real dataset values
- **Auto-filled specs** — engine size, cylinders, transmission, and fuel type populate automatically
- **Adjustable inputs** — sliders and dropdowns let you tweak specs before predicting
- **Instant prediction** — single click returns estimated fuel consumption in L/100km
- **Clean UI** — responsive two-column layout with a highlighted result card

---

## 🗂️ Project Structure

```
├── app.py                   # Streamlit frontend & prediction logic
├── train_model.py           # Model training, encoding, and saving
├── cleaned_car_details.csv  # Pre-processed dataset (required)
├── rf_model.pkl             # Trained Random Forest model (auto-generated)
├── encoders.pkl             # Label encoders for categorical columns (auto-generated)
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/fuel-predictor.git
cd fuel-predictor
```

### 2. Install dependencies

```bash
pip install pandas scikit-learn streamlit joblib
```

### 3. Train the model

Run this **once** before launching the app. It reads the dataset, encodes categorical features, trains the model, and saves `rf_model.pkl` and `encoders.pkl`.

```bash
python train_model.py
```

Expected output:
```
Cleaned dataset shape: (XXXX, 7)
Categorical data are encoded.
Training Data : (XXXX, 6)
Testing Data  : (XXXX, 6)
Model train successfully
Mean absolute error : 0.58 L/100km
R-squared score     : 94.15%
Model saved successfully.
```

### 4. Launch the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 🧠 How It Works

### Training (`train_model.py`)

| Step | Details |
|------|---------|
| Load data | Reads `cleaned_car_details.csv`, strips whitespace, uppercases all strings |
| Drop columns | Removes `YEAR`, `MODEL`, `EMISSIONS`, highway/combined consumption columns |
| Encode | Applies `LabelEncoder` to `MAKE`, `VEHICLE CLASS`, `TRANSMISSION`, `FUEL` |
| Split | 80% train / 20% test, `random_state=42` |
| Train | `RandomForestRegressor` with 100 trees, all CPU cores |
| Save | Exports `rf_model.pkl` and `encoders.pkl` via `joblib` |

### Prediction (`app.py`)

1. User selects car brand → models filter dynamically
2. First matching row auto-fills engine size, cylinders, transmission, fuel type
3. User can override any value via sliders/dropdowns
4. On button click: inputs are label-encoded, passed to the model, and the predicted L/100km value is displayed

---

## 📊 Dataset Columns Used

| Column | Type | Description |
|--------|------|-------------|
| `MAKE` | Categorical | Car brand/manufacturer |
| `VEHICLE CLASS` | Categorical | Body type (SUV, Sedan, etc.) |
| `ENGINE SIZE` | Numeric | Displacement in litres |
| `CYLINDERS` | Numeric | Number of engine cylinders |
| `TRANSMISSION` | Categorical | Gearbox type and number of gears |
| `FUEL` | Categorical | Fuel type (X, Z, D, E, N) |
| `FUEL CONSUMPTION` | Numeric | **Target** — City consumption in L/100km |

### Fuel Type Reference

| Code | Fuel |
|------|------|
| X | Regular Gasoline / Petrol |
| Z | Premium Gasoline / Petrol |
| D | Diesel |
| E | Ethanol Blend (E85) |
| N | Natural Gas / CNG |

---

## 🔧 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas | Data loading and manipulation |
| Scikit-learn | Model training and label encoding |
| Joblib | Model serialization |
| Streamlit | Web interface |

---

## 📈 Model Details

- **Algorithm:** Random Forest Regressor
- **Estimators:** 100 trees
- **Train/Test Split:** 80% / 20%
- **R² Score:** 94.15%
- **Mean Absolute Error:** 0.58 L/100km
- **Random State:** 42 (reproducible results)

---

## 🚀 Future Improvements

- Add CO₂ emissions prediction alongside fuel consumption
- Support multi-row prediction via CSV upload
- Add SHAP-based feature importance visualization
- Deploy to Streamlit Cloud or Hugging Face Spaces

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
