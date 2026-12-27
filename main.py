import tensorflow as tf

print(tf.__version__)

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib
import sklearn

print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Scikit-learn:", sklearn.__version__)

print("All libraries installed successfully!")
# Import required libraries
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer

# Load Breast Cancer dataset
data = load_breast_cancer()

# Separate input features and target
X = data.data
y = data.target

# Display dataset information
print("Dataset loaded successfully!")

print("Features shape:", X.shape)

print("Target shape:", y.shape)

print("Feature names:")
print(data.feature_names)

print("Target names:")
print(data.target_names)

# Convert dataset into DataFrame
df = pd.DataFrame(
    X,
    columns=data.feature_names
)

# Add target column
df["target"] = y

# Display first five records
print("\nFirst Five Records:")
print(df.head())
print("\nDataset Information:")

print("Total Rows:", df.shape[0])

print("Total Columns:", df.shape[1])

print("Dataset Shape:", df.shape)
print("\nAll Feature Names:")

for feature in data.feature_names:
    print(feature)
print("\nTarget Class Counts:")

print(df["target"].value_counts())

print("\nTarget Categories:")

print(data.target_names)
print("\nInput Features:")
print(X.shape)

print("\nOutput Labels:")
print(y.shape)
from sklearn.model_selection import train_test_split
# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display shapes

print("\nTraining and Testing Data")

print("X_train:", X_train.shape)

print("X_test:", X_test.shape)

print("y_train:", y_train.shape)

print("y_test:", y_test.shape)

from sklearn.preprocessing import StandardScaler
# Feature Scaling

scaler = StandardScaler()

# Fit and transform training data

X_train = scaler.fit_transform(X_train)

# Transform testing data

X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed!")

print("Scaled Training Data:", X_train.shape)

print("Scaled Testing Data:", X_test.shape)
import tensorflow as tf
# Step 6: ANN Model Development

model = tf.keras.Sequential([

    # Input Layer
    tf.keras.layers.Input(shape=(30,)),

    # Hidden Layer 1
    tf.keras.layers.Dense(
        16,
        activation="relu"
    ),

    # Hidden Layer 2
    tf.keras.layers.Dense(
        8,
        activation="relu"
    ),

    # Output Layer
    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )

])

# Display model architecture
model.summary()

# Step 7: Model Compilation

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]

)
print("\nModel compiled successfully!")
# Step 8: Model Training

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

print("\nModel training completed!")
# Step 9: Model Evaluation

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nModel Evaluation Results")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")
# Step 10: Model Prediction

y_pred_probability = model.predict(X_test)

y_pred = (y_pred_probability >= 0.5).astype(int)

print("\nActual Values:")
print(y_test[:10])

print("\nPredicted Values:")
print(y_pred[:10].flatten())

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
# Step 11: Model Performance Metrics

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Malignant", "Benign"]
))

print("\nPerformance Metrics:")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

malignant_recall = recall_score(y_test, y_pred, pos_label=0)
print("Malignant Recall:", malignant_recall)

import matplotlib.pyplot as plt
# Step 12: Training and Validation Accuracy Graph

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("ANN Model Training Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.savefig("output/training_accuracy.png")

plt.show()

print("\nAccuracy graph saved successfully!")

# Step 13: Confusion Matrix Visualization

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")

plt.title("Breast Cancer ANN - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Malignant", "Benign"])
plt.yticks([0, 1], ["Malignant", "Benign"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig("output/confusion_matrix.png")

plt.show()

print("\nConfusion Matrix Graph Saved Successfully!")

model.save("output/breast_cancer_ann.keras")
print("\nANN Model Saved Successfully!")

import joblib
# Step 15: Save StandardScaler

joblib.dump(scaler, "output/scaler.pkl")

print("\nScaler Saved Successfully!")
