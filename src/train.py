import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


# loading cleaned hotel booking dataset
df = pd.read_csv("data/hotel_booking_cleaned.csv")


# features used for prediction
features = [
    "lead_time",
    "adr",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "total_of_special_requests"
]

# input and output data
X = df[features]
y = df["is_canceled"]


# splitting dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# creating random forest model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42
)


# putting model inside pipeline
pipeline = Pipeline([
    ("model", rf_model)
])


# training the model
print("Training started...")

pipeline.fit(X_train, y_train)

print("Training completed")


# saving trained model
with open("models/model.pkl", "wb") as file:
    pickle.dump(pipeline, file)

print("Model saved successfully")