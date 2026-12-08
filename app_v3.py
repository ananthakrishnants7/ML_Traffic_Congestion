
import streamlit as st
import pandas as pd
import joblib


# ---------------------------------
# 1. Load Trained Model
# ---------------------------------

@st.cache_resource
def load_model():
    return joblib.load(r"Models\traffic_model_v3.pkl")


model_data = load_model()

model = model_data["model"]
scaler = model_data["scaler"]
features = model_data["features"]


# ---------------------------------
# 2. Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Traffic Congestion Predictor",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Traffic Congestion Predictor")

st.write(
    "Predict traffic volume using weather conditions "
    "and date-related information."
)

st.divider()


# ---------------------------------
# 3. User Inputs
# ---------------------------------

st.subheader("Enter Traffic Conditions")

col1, col2 = st.columns(2)


with col1:

    temperature = st.number_input(
        "Temperature (Kelvin)",
        min_value=200.0,
        max_value=330.0,
        value=293.0
    )

    rain = st.number_input(
        "Rain (mm)",
        min_value=0.0,
        value=0.0
    )

    snow = st.number_input(
        "Snow (mm)",
        min_value=0.0,
        value=0.0
    )

    clouds = st.slider(
        "Cloud Coverage (%)",
        min_value=0,
        max_value=100,
        value=50
    )


with col2:

    weather = st.selectbox(
        "Weather Condition",
        model_data["weather_options"]
    )

    holiday = st.selectbox(
        "Holiday",
        model_data["holiday_options"]
    )

    date = st.date_input(
        "Select Date"
    )

    hour = st.slider(
        "Select Hour",
        min_value=0,
        max_value=23,
        value=12
    )


# ---------------------------------
# 4. Prediction
# ---------------------------------

st.divider()

if st.button("Predict Traffic Volume", type="primary"):

    # ---------------------------------
    # Extract Date Features
    # ---------------------------------

    month = date.month
    day = date.day
    dayofweek = date.weekday()


    # ---------------------------------
    # Feature Engineering
    # ---------------------------------

    # Saturday = 5, Sunday = 6
    is_weekend = int(dayofweek in [5, 6])

    # Rush hour: 6 AM to 6 PM
    is_rushhour = int(hour in range(6, 19))


    # ---------------------------------
    # Create Input DataFrame
    # ---------------------------------

    input_data = pd.DataFrame({

        "temp": [temperature],
        "rain_1h": [rain],
        "snow_1h": [snow],
        "clouds_all": [clouds],

        "holiday": [holiday],
        "weather_main": [weather],

        "Month": [month],
        "Day": [day],
        "Dayofweek": [dayofweek],
        "Hour": [hour],

        # Engineered Features
        "is_weekend": [is_weekend],
        "is_rushhour": [is_rushhour]

    })


    # ---------------------------------
    # One-Hot Encoding
    # ---------------------------------

    input_encoded = pd.get_dummies(
        input_data,
        dtype=int
    )


    # ---------------------------------
    # Match Training Features
    # ---------------------------------

    input_encoded = input_encoded.reindex(
        columns=features,
        fill_value=0
    )


    # ---------------------------------
    # Feature Scaling
    # ---------------------------------

    input_scaled = scaler.transform(input_encoded)


    # ---------------------------------
    # Generate Prediction
    # ---------------------------------

    prediction = model.predict(input_scaled)[0]


    # ---------------------------------
    # Display Prediction
    # ---------------------------------

    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Traffic Volume",
        value=f"{prediction:,.0f} vehicles"
    )


    # ---------------------------------
    # Traffic Classification
    # ---------------------------------

    if prediction < 1000:

        st.success("🟢 Low Traffic")

    elif prediction < 3000:

        st.info("🔵 Moderate Traffic")

    elif prediction < 5000:

        st.warning("🟠 High Traffic")

    else:

        st.error("🔴 Very High Traffic")
