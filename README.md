Breast Cancer Classification Using Artificial Neural Network (ANN)

1. Introduction

Breast cancer is one of the major health concerns worldwide. Early identification and classification can support medical research and further clinical investigation.

This project develops a Machine Learning classification model using an Artificial Neural Network (ANN). The model analyzes breast cancer diagnostic measurements and classifies tumor records into two categories: Malignant and Benign.

The project uses Python and TensorFlow/Keras to build, train, evaluate, and save the neural network model.

Note: This project is developed for educational purposes only. It is not a medical diagnostic system.

2. Project Objectives

The main objectives of this project are:

- To understand Artificial Neural Networks.
- To load and explore a breast cancer dataset.
- To perform data preprocessing and feature scaling.
- To build an ANN classification model.
- To train the model using training data.
- To evaluate model performance using classification metrics.
- To visualize training accuracy and confusion matrix.
- To save the trained model for future predictions.

3. Dataset Description

This project uses the Breast Cancer Wisconsin Diagnostic dataset available through Scikit-learn.

Dataset loading function:

"load_breast_cancer()"

Dataset information:

- Total Records: 569
- Total Input Features: 30
- Output Classes: 2
- Class 0: Malignant
- Class 1: Benign

The dataset contains numerical measurements describing characteristics of cell nuclei obtained from breast mass images.

Important Features

Some of the dataset features include:

- Mean Radius
- Mean Texture
- Mean Perimeter
- Mean Area
- Mean Smoothness
- Mean Compactness
- Mean Concavity
- Mean Symmetry
- Worst Radius
- Worst Area

4. Technologies and Libraries Used

Programming Language

- Python

Deep Learning Framework

- TensorFlow
- Keras

Data Processing

- NumPy
- Pandas

Data Visualization

- Matplotlib

Machine Learning

- Scikit-learn

Model Saving

- Joblib

Development Environment

- Visual Studio Code

5. Project Architecture

The Artificial Neural Network consists of four main layers.

Layer| Neurons| Activation
Input Layer| 30| —
Hidden Layer 1| 16| ReLU
Hidden Layer 2| 8| ReLU
Output Layer| 1| Sigmoid

Activation Functions

ReLU: Used in hidden layers to introduce non-linearity.

Sigmoid: Converts the final output into a probability between 0 and 1.

6. Data Preprocessing

The following preprocessing steps are performed:

1. Load the dataset.
2. Separate input features and target labels.
3. Split the dataset into training and testing data.
4. Apply StandardScaler to standardize the features.
5. Fit the scaler only on training data.
6. Transform both training and testing data.

Dataset Splitting

- Training Data: 80%
- Testing Data: 20%

Random state: 42

Stratified splitting is used to preserve class proportions.

7. ANN Model Training

The model is compiled using the following configuration:

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Evaluation Metric: Accuracy
- Epochs: 30
- Batch Size: 16
- Validation Split: 20%

The ANN learns patterns from the training data and uses validation data to monitor its performance during training.

8. Model Evaluation

The trained model is evaluated using the testing dataset.

The following performance metrics are calculated:

Accuracy

Measures the proportion of correctly classified records.

Precision

Measures how many predicted positive records are actually positive.

Recall

Measures how many actual positive records are correctly identified.

F1 Score

Represents the harmonic mean of precision and recall.

Confusion Matrix

Shows the number of correct and incorrect predictions for both classes.

9. Data Visualization

The project generates two important visualizations:

Training Accuracy Graph

Displays training accuracy and validation accuracy across 30 epochs.

Confusion Matrix

Visualizes actual labels against predicted labels to understand classification performance.

10. Model Saving

The trained ANN model is saved in Keras format.

Model file: "breast_cancer_ann.keras"

The StandardScaler is saved separately using Joblib.

Scaler file: "scaler.pkl"

These files can be loaded later to make predictions without retraining the model.

11. Prediction Process

A separate Python program named "predict.py" is used for prediction.

The prediction workflow:

1. Load the saved ANN model.
2. Load the saved StandardScaler.
3. Load the demonstration dataset.
4. Select a test record.
5. Apply feature scaling.
6. Generate a prediction probability.
7. Classify the record as Malignant or Benign.

12. Project Folder Structure

Breast_Cancer_ANN/
│
├── main.py
├── predict.py
├── requirements.txt
├── README.md
│
└── outputs/
    ├── breast_cancer_ann.keras
    ├── scaler.pkl
    ├── training_accuracy.png
    └── confusion_matrix.png

13. Installation and Execution

Step 1: Install Required Libraries

pip install -r requirements.txt

Step 2: Run the Main Program

python main.py

Step 3: Run the Prediction Program

python predict.py

14. Results

The ANN model was trained using the Breast Cancer Wisconsin Diagnostic dataset.

The model's performance was analyzed using:

- Test Accuracy
- Test Loss
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Training and Validation Accuracy Graph

The prediction program successfully loads the saved model and scaler to classify a selected test record.

Actual performance values should be added here after running the project:

- Test Accuracy: [Enter your actual result]
- Test Loss: [Enter your actual result]
- Precision: [Enter your actual result]
- Recall: [Enter your actual result]
- F1 Score: [Enter your actual result]

15. Advantages

- Uses an Artificial Neural Network for binary classification.
- Performs automatic pattern learning from numerical data.
- Uses feature scaling for preprocessing.
- Evaluates performance with multiple metrics.
- Saves the trained model for reuse.
- Provides graphical visualization of results.

16. Future Enhancements

- Develop a simple web application using Streamlit.
- Add a user-friendly prediction interface.
- Experiment with different ANN architectures.
- Perform hyperparameter tuning.
- Compare ANN performance with other classification algorithms.
- Improve model interpretability using explainable AI techniques.

17. Conclusion

This project demonstrates the implementation of an Artificial Neural Network for breast cancer classification using Python and TensorFlow/Keras.

The complete workflow includes dataset exploration, preprocessing, feature scaling, ANN model development, training, evaluation, visualization, and prediction.

Through this project, practical knowledge of deep learning, neural networks, binary classification, and model evaluation is developed.

---

Project Title: Breast Cancer Classification Using ANN
Domain: Artificial Intelligence and Machine Learning
Programming Language: Python
Framework: TensorFlow / Keras
Development Tool: Visual Studio Code

Disclaimer: This project is intended only for academic and educational purposes and must not be used for medical diagnosis.