# Step 16: Prediction using Saved ANN Model

import tensorflow as tf
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Load saved model
model = tf.keras.models.load_model(
    "output/breast_cancer_ann.keras"
)

# Load saved scaler
scaler = joblib.load("output/scaler.pkl")

# Load dataset for demonstration
data = load_breast_cancer()

X = data.data
y = data.target

# Split dataset using the same settings
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Take one test record
sample = X_test[0:1]

# Apply saved scaler
sample_scaled = scaler.transform(sample)

# Make prediction
prediction = model.predict(sample_scaled)

if prediction[0][0] >= 0.5:
    result = "Benign"
else:
    result = "Malignant"

print("\nBreast Cancer Prediction")
print("------------------------")
print("Predicted Result:", result)
print("Prediction Probability:", prediction[0][0])
print("Actual Result:", data.target_names[y_test[0]])