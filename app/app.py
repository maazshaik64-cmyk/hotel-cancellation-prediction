import streamlit as st
import sys
import os

# =========================
# PATH SETUP
# =========================

# Get absolute path of the repo root (one level up from app/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Add src/ to path so predict.py can be imported
sys.path.append(os.path.join(BASE_DIR, 'src'))

from predict import load_model, predict


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Hotel Cancellation Predictor",
    page_icon="🏨",
    layout="centered"
)


# =========================
# LOAD MODEL (cached)
# =========================

@st.cache_resource
def get_model():
    model_path = os.path.join(BASE_DIR, 'models', 'model.pkl')
    return load_model(model_path)

model = get_model()


# =========================
# TITLE
# =========================

st.title("🏨 Hotel Booking Cancellation Prediction")
st.write("Predict whether a booking will be cancelled based on booking details.")
st.divider()


# =========================
# USER INPUTS
# =========================

col1, col2 = st.columns(2)

with col1:
    lead_time = st.number_input(
        "Lead Time (days)",
        min_value=0,
        help="Number of days between booking and arrival"
    )

    adr = st.number_input(
        "ADR (Average Daily Rate)",
        min_value=0.0,
        help="Average price per night in euros"
    )

    adults = st.number_input(
        "Adults",
        min_value=1,
        value=2
    )

    children = st.number_input(
        "Children",
        min_value=0
    )

with col2:
    babies = st.number_input(
        "Babies",
        min_value=0
    )

    previous_cancellations = st.number_input(
        "Previous Cancellations",
        min_value=0,
        help="Number of times guest previously cancelled"
    )

    special_requests = st.number_input(
        "Special Requests",
        min_value=0,
        help="Number of special requests made by guest"
    )


# =========================
# PREDICTION
# =========================

st.divider()

if st.button("🔍 Predict", use_container_width=True, type="primary"):

    result = predict(
        model=model,
        lead_time=lead_time,
        adr=adr,
        adults=adults,
        children=children,
        babies=babies,
        previous_cancellations=previous_cancellations,
        special_requests=special_requests
    )

    if result['prediction'] == 1:
        st.error(
            f"❌ {result['label']}  \n"
            f"Confidence: **{result['confidence']}%**"
        )
    else:
        st.success(
            f"✅ {result['label']}  \n"
            f"Confidence: **{result['confidence']}%**"
        )