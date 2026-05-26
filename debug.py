import os
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
import sys

os.chdir(r"d:\AgriAI")
print("Working Directory:", os.getcwd())
try:
    path = os.path.join("saved_model", "disease_classes.pkl")
    with open(path, "rb") as f:
        classes = pickle.load(f)
        print("Classes length:", len(classes))
        print("Classes:", classes)
except Exception as e:
    print("Error reading classes:", e)

try:
    model_path = os.path.join("saved_model", "disease_model.best.keras")
    model = load_model(model_path, compile=False)
    print("Model Output Shape:", model.output_shape)
except Exception as e:
    print("Error loading model:", e)
