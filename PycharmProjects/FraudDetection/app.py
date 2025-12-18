import streamlit as st
import numpy as np
import pickle

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Fraud Detection System")
st.write("Enter transaction details to predict whether the transaction is **Fraud** or **Legit**")

# ---------------------------------
# Load Trained Model
# ---------------------------------
@st.cache_resource
def load_model():
    with open("gradient_boost_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# ---------------------------------
# User Input Section
# ---------------------------------
st.subheader("📝 Transaction Details")

transaction_id = st.number_input(
    "Transaction ID",
    min_value=0,
    step=1
)

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    step=1.0
)

transaction_hour = st.slider(
    "Transaction Hour (0–23)",
    0, 23, 12
)

foreign_transaction = st.radio(
    "Foreign Transaction?",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

location_mismatch = st.radio(
    "Location Mismatch?",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

device_trust_score = st.slider(
    "Device Trust Score (0 = Low, 100 = High)",
    0, 100, 70
)

velocity_last_24h = st.number_input(
    "Number of transactions in last 24 hours",
    min_value=0,
    step=1
)

cardholder_age = st.number_input(
    "Cardholder Age",
    min_value=18,
    max_value=100,
    step=1
)

# ---------------------------------
# Prediction
# ---------------------------------
if st.button("🔍 Predict Fraud"):
    input_data = np.array([[
        transaction_id,
        amount,
        transaction_hour,
        foreign_transaction,
        location_mismatch,
        device_trust_score,
        velocity_last_24h,
        cardholder_age
    ]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("🔎 Prediction Result")

    if prediction == 1:
        st.error(
            f"⚠️ **Fraudulent Transaction Detected**\n\n"
            f"Fraud Probability: **{probability:.2f}**"
        )
    else:
        st.success(
            f"✅ **Legitimate Transaction**\n\n"
            f"Fraud Probability: **{probability:.2f}**"
        )
