# 🚗 Intelligent Car Fuel Consumption Predictor
 
An AI-powered web application built with Streamlit that predicts a car's
fuel consumption in real-time based on its specifications using a
trained Random Forest machine learning model.
 
---
 
## 🔗 Live Demo
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://car-fuel-consumption-predictor-lakspvv6sgzic78ylpyenc.streamlit.app/)
 
---
 
## 📌 Project Overview
 
This project was developed as part of the 8th Semester Internship at
**Infolabz IT Services, Rajkot** under Gujarat Technological University.
 
The system uses a real-world Canadian vehicle fuel consumption dataset of
**22,556 records**, covering a wide range of car brands, models, engine
types, and transmission configurations to deliver accurate fuel efficiency
predictions in **L/100km**.
 
---

## 📸 Dashboard Preview

![Main Dashboard](C:\Pyhton\CAR _FUEL_Prediction\assets\dashboard_main.png)

![Prediction Output](C:\Pyhton\CAR _FUEL_Prediction\assets\prediction_output.png)

---

## 🚀 Features
 
- **Smart Brand → Model Selector** with cascading filter logic
- **Auto-Filled Specifications** — engine size, cylinders, transmission, and fuel type pre-populated from dataset
- **Adjustable Inputs** — sliders and dropdowns to customize car specs before predicting
- **Real-Time ML Prediction** — instant fuel consumption estimate on button click
- **Highlighted Result Card** — clean prediction display with model accuracy stats
- **Fuel Type Reference** — human-readable labels for all fuel codes (X, Z, D, E, N)
---
 
## 🤖 Machine Learning
 
| Detail | Value |
|--------|-------|
| Algorithm | Random Forest Regressor |
| Training Records | 18,044 |
| Test Records | 4,512 |
| R² Score | 0.9415 (94.15%) |
| MAE | 0.58 L/100km |
| Features Used | 6 |
| Outlier Handling | Dataset pre-cleaned |
 
### Top Features Used for Prediction
1. Make (Car Brand)
2. Vehicle Class
3. Engine Size (L)
4. Cylinders
5. Transmission Type
6. Fuel Type
---
 
## 🏗️ Project Structure
 
```
car-fuel-predictor/
│
├── app.py                      # Main Streamlit app & prediction UI
├── train_model.py              # ML model training script
├── cleaned_car_details.csv     # Pre-processed vehicle dataset (22,556 rows)
├── rf_model.pkl                # Trained Random Forest model
├── encoders.pkl                # Label encoders for categorical features
└── requirements.txt            # Python dependencies
```
 
---
 
## 📊 App Interface
 
| Section | Description |
|---------|-------------|
| Car Selection | Select car brand; model list filters dynamically |
| Auto-Filled Specs | Engine size, cylinders, transmission, fuel type pre-filled |
| Manual Overrides | Adjust any spec using sliders and dropdowns |
| Prediction Result | Fuel consumption in L/100km with R² and MAE displayed |
 
---
 
## 🛠️ Tech Stack
 
| Layer | Tools |
|-------|-------|
| Dashboard | Streamlit |
| ML Model | Scikit-Learn (RandomForestRegressor) |
| Data Processing | Pandas, NumPy |
| Model Saving | Joblib |
| Language | Python 3.x |
 
---
 
## ⚙️ Run Locally
 
```bash
# 1. Clone the repository
git clone https://github.com/aryankasundra509/car-fuel-consumption-predictor.git
 
# 2. Navigate to project folder
cd car-fuel-consumption-predictor
 
# 3. Install dependencies
pip install -r requirements.txt
 
# 4. Train the model (run once before launching the app)
python train_model.py
 
# 5. Launch the app
streamlit run app.py
```
 
### Expected Output After Training
 
```
Cleaned dataset shape: (22556, 7)
Categorical data are encoded.
Training Data : (18044, 6)
Testing Data  : (4512, 6)
Model train successfully
Mean absolute error : ± 0.58 L/100km
R-squared score     : 94.15%
Model saved successfully.
```
 
---
 
## 📁 Dataset Info
 
- **Source:** Canadian Vehicle Fuel Consumption Ratings
- **Records:** 22,556 rows, cleaned and pre-processed
- **Features:** 25 raw columns → 6 selected for training
- **Target:** City fuel consumption in L/100km
- **Encoding:** Label Encoding applied to all categorical columns

---

### Fuel Type Reference
 
| Code | Fuel Type |
|------|-----------|
| X | Regular Gasoline / Petrol |
| Z | Premium Gasoline / Petrol |
| D | Diesel |
| E | Ethanol Blend (E85) |
| N | Natural Gas / CNG |
 
---
 
## 👨‍💻 Author

**Aryan Kasundra**
- GitHub: [@aryankasundra509](https://github.com/aryankasundra509)