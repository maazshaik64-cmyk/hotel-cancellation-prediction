import pandas as pd



# FEATURE LIST


FEATURES = [
    'lead_time',
    'adr',
    'adults',
    'children',
    'babies',
    'previous_cancellations',
    'total_of_special_requests'
]

TARGET = 'is_canceled'


# PREPROCESS DATA


def preprocess(df: pd.DataFrame) -> tuple:
    """
    Cleans and prepares the raw dataframe for training.
    Returns X (features) and y (target).
    """

    # Drop rows with missing values in required columns
    required_cols = FEATURES + [TARGET]
    df = df.dropna(subset=required_cols)

    # Remove negative ADR values (data quality)
    df = df[df['adr'] >= 0]

    # Cap extreme lead times (> 730 days is likely erroneous)
    df = df[df['lead_time'] <= 730]

    # Ensure non-negative guest counts
    df = df[df['adults'] >= 1]

    X = df[FEATURES]
    y = df[TARGET]

    return X, y


# PREPROCESS SINGLE INPUT


def preprocess_input(
    lead_time: float,
    adr: float,
    adults: int,
    children: int,
    babies: int,
    previous_cancellations: int,
    special_requests: int
) -> pd.DataFrame:
    """
    Converts raw user inputs into a DataFrame
    ready for model prediction.
    """

    input_data = {
        'lead_time': [lead_time],
        'adr': [adr],
        'adults': [adults],
        'children': [children],
        'babies': [babies],
        'previous_cancellations': [previous_cancellations],
        'total_of_special_requests': [special_requests]
    }

    return pd.DataFrame(input_data)