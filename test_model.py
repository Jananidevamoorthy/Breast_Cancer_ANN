import tensorflow as tf

model = tf.keras.models.load_model(
    "output/breast_cancer_ann.keras"
)

print("Model loaded successfully!")

model.summary()
