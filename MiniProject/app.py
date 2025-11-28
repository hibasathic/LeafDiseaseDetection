import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load the trained model
model = load_model("leaf_disease_augmented_model.keras")

# Define class labels
class_labels = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

# Function to preprocess the uploaded image
def preprocess_image(uploaded_image):
    img = Image.open(uploaded_image)
    img = img.convert('RGB')  # Ensure it's 3 channels
    img = img.resize((128, 128))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize
    return np.expand_dims(img_array, axis=0)

# Prediction function
def predict(image_file):
    processed = preprocess_image(image_file)
    predictions = model.predict(processed)[0]
    top_index = np.argmax(predictions)
    predicted_label = class_labels[top_index]
    confidence = predictions[top_index]
    return predicted_label, confidence

# Streamlit UI
st.set_page_config(page_title="Leaf Disease Detection", layout="centered")
st.title("🌿 Leaf Disease Detection")
st.write("Upload a leaf image")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Leaf Image", use_container_width=True)

    with st.spinner("Predicting..."):
        label, confidence = predict(uploaded_file)

    st.success(f"### 🩺 Prediction: {label}")
    st.info(f"Confidence: {confidence * 100:.2f}%")
