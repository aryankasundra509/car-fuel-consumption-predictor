import pandas as pd
import streamlit as st
import joblib

st.set_page_config("AI Fuel Predictor", page_icon="🚗", layout="wide")

# Data caching ( for Dataframes )
@st.cache_data 
def load_car_data():
    df = pd.read_csv("cleaned_car_details.csv")
    df.columns = df.columns.str.strip().str.upper()
    df = df.apply(lambda x: x.str.strip().str.upper() if x.dtype == "object" else x)

    return df

# Resource caching (For ML model and encoders)
@st.cache_resource
def load_ml_assets():
    model = joblib.load("rf_model.pkl")
    encoders = joblib.load("encoders.pkl")

    return model, encoders 

df = load_car_data()
model, encoders = load_ml_assets()

st.title("Intelligent Car Fuel Consumption Predictor", text_alignment= "left")

# User Interface

st.subheader("🚗 Car Selection")

col1, col2 = st.columns(2)

with col1:
    # Get unique make from dataset and sort them
    make_list = df["MAKE"].unique().tolist()
    make_list.sort()
    selected_make = st.selectbox("Select Car Brand", make_list)

with col2:
    # select car model related to the selected car make(brand)
    filtered_models = df[df["MAKE"] == selected_make]["MODEL"].unique().tolist()
    filtered_models.sort()
    selected_model = st.selectbox("Select Car Model", filtered_models)

st.divider()

# Auto fill other car specifications

car_specs = df[(df["MAKE"] == selected_make) & (df["MODEL"] == selected_model)].iloc[0]

st.subheader("⚙️ Auto-Filled Specifications")

fuel_mapping = {
    "X" : "Regular Gasoline/Petrol (X)",
    "Z" : "Premium Gasoline/Petrol (Z)",
    "D" : "Diesel (D)",
    "E" : "Ethanol Blend Petrol (E)",
    "N" : "Natural Gas/CNG (N)"
}

col3, col4 = st.columns(2)

with col3:
    # Engien size slider
    engine_input = st.slider("Engine Size (L)",
                             min_value=1.0, max_value=8.4,
                             value= float(car_specs["ENGINE SIZE"]), step=0.1)
        
    # Transmission selectbox
    trans_classes = list(encoders["TRANSMISSION"].classes_)
    trans_default_idx = trans_classes.index(car_specs["TRANSMISSION"])

    trans_input = st.selectbox("Transmission Type", options= trans_classes, index=trans_default_idx,
                            help="A=Auto, AM=Auto Manual, AS=Auto Select, M=Manual, followed by gears.")
    

with col4:
    # Cylinder slider
    cyl_input = st.slider("Cylinders", 3, 16, value= int(car_specs["CYLINDERS"]), step = 1)

    # Fuel Type Selectbox
    fuel_classes = list(encoders["FUEL"].classes_)
    fuel_default_idx = fuel_classes.index(car_specs["FUEL"])

    fuel_input = st.selectbox("Fuel Type", options= fuel_classes, index= fuel_default_idx,
                              format_func= lambda x: fuel_mapping.get(x, x))

st.divider()

#  Prediction

if st.button("Predict Fuel Consumption", type="primary", use_container_width= True):

    # Encode user inputs
    encoded_make = encoders["MAKE"].transform([car_specs["MAKE"]])[0]
    encoded_class = encoders["VEHICLE CLASS"].transform([car_specs["VEHICLE CLASS"]])[0]
    encoded_trans = encoders["TRANSMISSION"].transform([trans_input])[0]
    encoded_fuel = encoders["FUEL"].transform([fuel_input])[0]

    # Convert user inputs into dataframe
    input_df = pd.DataFrame([[encoded_make, encoded_class, engine_input, cyl_input, encoded_trans, encoded_fuel]],
                            columns= ['MAKE', 'VEHICLE CLASS', 'ENGINE SIZE', 'CYLINDERS', 'TRANSMISSION', 'FUEL'])

    prediction = model.predict(input_df)[0]

    st.divider()

    st.markdown("### 📊 Prediction Result")
    
    prediction = model.predict(input_df)[0]

    mileage_kmpl = 100 / prediction

    main_val = f"{prediction:.2f} L/100km"

    desc = f"<span style='color: #ffffff; font-size: 30px; font-weight: bold;'>Indian Mileage: {mileage_kmpl:.2f} km/L</span><br><br><span style='font-size: 18px; color: #dcdcdc;'>🎯 Model Accuracy (R²): 94.15% &nbsp; | &nbsp; 📏 MAE: 0.58 ±</span>"
  
    st.markdown(f"""
        <div style="
            background-color: #00CC4417;
            border: 2px solid #00CC44;
            border-radius: 12px;
            padding: 30px;
            text-align: center;
            width: 36%;
            margin: 0 auto;
        ">
            <div style="font-size: 36px;">Estimated Fuel Consumption<br></div>
            <div style="
                font-size: 46px;
                font-weight: bold;
                color: #00CC44;
                margin: 0px 0;
            ">{main_val}</div>
            <div style="
                font-size: 17px;
                color: #CCCCCC;
            ">{desc}</div>
        </div>
    """, unsafe_allow_html=True)