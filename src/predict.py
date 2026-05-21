import pickle
import pandas as pd

from preprocessing import preprocess_input



# LOAD MODEL


def load_model(model_path: str = 'models/model.pkl'):
    """
    Loads the trained model pipeline from disk.
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model


# PREDICT


def predict(
    model,
    lead_time: float,
    adr: float,
    adults: int,
    children: int,
    babies: int,
    previous_cancellations: int,
    special_requests: int
) -> dict:
    """
    Runs prediction for a single booking input.
    Returns label and confidence probability.
    """

    input_df = preprocess_input(
        lead_time=lead_time,
        adr=adr,
        adults=adults,
        children=children,
        babies=babies,
        previous_cancellations=previous_cancellations,
        special_requests=special_requests
    )

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    label = (
        "Booking Likely To Be Cancelled"
        if prediction == 1
        else "Booking Likely To Be Retained"
    )

    confidence = (
        round(probability[1] * 100, 2)
        if prediction == 1
        else round(probability[0] * 100, 2)
    )

    return {
        'prediction': int(prediction),
        'label': label,
        'confidence': confidence
    }