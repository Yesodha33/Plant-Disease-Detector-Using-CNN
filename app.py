# Plant Disease Detector
import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Crop Disease Detector", page_icon="🌿")
st.title("🌿 Plant Disease Detection")
st.write("Take a photo or upload a clear leaf image to identify the crop and disease.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "plant_model.tflite")
CLASSES_PATH = os.path.join(BASE_DIR, "classes.json")

@st.cache_resource
def load_model_and_classes():
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    return interpreter, class_names

interpreter, class_names = load_model_and_classes()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
_, height, width, _ = input_details[0]["shape"]
input_dtype = input_details[0]["dtype"]

input_method = st.radio("Select input method:", ["Upload Leaf Photo", "Use Camera"], horizontal=True)

image_source = None
if input_method == "Upload Leaf Photo":
    image_source = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png", "webp"])
else:
    image_source = st.camera_input("Take a photo of a single leaf")

if image_source is not None:
    image = Image.open(image_source).convert("RGB")
    st.image(image, caption="Selected Leaf", width="stretch")

    # Preprocess image
    img_resized = image.resize((width, height))
    img_array = np.expand_dims(np.array(img_resized), axis=0).astype(input_dtype)

    # Run inference
    interpreter.set_tensor(input_details[0]["index"], img_array)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]["index"])[0]

    # Top 3 predictions
    top3_indices = np.argsort(preds)[::-1][:3]
    top_confidence = float(preds[top3_indices[0]]) * 100

    st.subheader("Diagnosis Results")
    if top_confidence < 70.0:
        st.warning("⚠️ Low confidence (<70%). Try moving closer to a single leaf with plain lighting and less background clutter.")

    for rank, idx in enumerate(top3_indices, start=1):
        raw_label = class_names[idx] if isinstance(class_names, list) else class_names[str(idx)]
        clean_label = raw_label.replace("___", " — ").replace("_", " ")
        confidence = float(preds[idx]) * 100
        st.write(f"**{rank}. {clean_label}** ({confidence:.2f}%)")
        st.progress(min(max(int(confidence), 0), 100))
