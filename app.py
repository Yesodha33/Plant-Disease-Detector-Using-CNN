import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Crop Disease Detector", page_icon="🌿", layout="wide")
st.title("🌿 Plant Disease Detection")
st.write("Take a photo or upload one or more clear leaf images to identify the crop and disease.")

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

input_method = st.radio("Select input method:", ["Upload Leaf Photos", "Use Camera"], horizontal=True)

images_to_process = []
if input_method == "Upload Leaf Photos":
    uploaded_files = st.file_uploader(
        "Choose leaf images...",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True
    )
    if uploaded_files:
        images_to_process = uploaded_files
else:
    camera_photo = st.camera_input("Take a photo of a single leaf")
    if camera_photo:
        images_to_process = [camera_photo]

for file in images_to_process:
    st.divider()
    col1, col2 = st.columns([1, 2])
    image = Image.open(file).convert("RGB")

    with col1:
        st.image(image, caption=file.name, width="stretch")

    img_resized = image.resize((width, height))
    img_array = np.expand_dims(np.array(img_resized), axis=0).astype(input_dtype)
    interpreter.set_tensor(input_details[0]["index"], img_array)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]["index"])[0]

    top3_indices = np.argsort(preds)[::-1][:3]
    top_confidence = float(preds[top3_indices[0]]) * 100

    with col2:
        st.subheader("Diagnosis Results")
        if top_confidence < 70.0:
            st.warning("⚠️ Low confidence (<70%). Try moving closer to a single leaf with plain lighting.")

        for rank, idx in enumerate(top3_indices, start=1):
            confidence = float(preds[idx]) * 100
            if rank > 1 and confidence < 0.1:
                continue
            raw_label = class_names[idx] if isinstance(class_names, list) else class_names[str(idx)]
            parts = raw_label.split("___")
            crop_name = parts[0].replace("_", " ")
            status_name = parts[1].replace("_", " ") if len(parts) > 1 else ""
            st.write(f"**{rank}. Crop:** {crop_name} | **Condition:** {status_name} ({confidence:.2f}%)")
            st.progress(min(max(int(confidence), 0), 100))
