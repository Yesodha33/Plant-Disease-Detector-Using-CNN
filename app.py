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

# Tunable leaf-gate thresholds (adjust after testing on your own healthy & blighted leaves)
MIN_LEAF_RATIO = 0.25       # Fraction of image pixels matching foliage HSV ranges
MIN_CONFIDENCE = 70.0       # Minimum top-1 % to show a diagnosis
MIN_MARGIN = 25.0           # Minimum (top-1 % - top-2 %) gap

@st.cache_resource
def load_model_and_classes():
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    return interpreter, class_names

def analyze_leaf_likeliness(pil_img: Image.Image) -> tuple[bool, float, str]:
    """Heuristic check for foliage pixels (green, yellow-green, and scorched/brownish-green)."""
    w, h = pil_img.size
    if min(w, h) < 64:
        return False, 0.0, "Image is too small to reliably inspect a leaf."

    hsv = np.array(pil_img.resize((256, 256)).convert("HSV"), dtype=np.uint8)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Pillow HSV ranges: H in [0, 255] (approx 2x OpenCV H), S/V in [0, 255]
    # Covers green leaves (~45-125) and chlorotic/blighted yellow-olive tones (~25-45)
    foliage_mask = (
        (hue >= 25) & (hue <= 130) &
        (sat >= 35) &
        (val >= 25)
    )
    ratio = float(np.mean(foliage_mask))
    if ratio < MIN_LEAF_RATIO:
        return False, ratio, f"Low foliage coverage ({ratio * 100:.1f}%)."
    return True, ratio, ""

def run_tflite_inference(interpreter, input_details, output_details, pil_img: Image.Image) -> np.ndarray:
    _, height, width, _ = input_details[0]["shape"]
    input_dtype = input_details[0]["dtype"]
    quant_scale, quant_zero_point = input_details[0]["quantization"]

    img_resized = pil_img.resize((width, height))
    arr = np.array(img_resized)

    if np.issubdtype(input_dtype, np.floating):
        # Match your training pipeline: keep [0, 255] if Rescaling is inside the model,
        # or divide by 255.0 if your model expects [0, 1].
        arr = arr.astype(input_dtype)
    else:
        if quant_scale and quant_scale > 0:
            arr = np.clip(np.round(arr / quant_scale + quant_zero_point), 0, 255)
        arr = arr.astype(input_dtype)

    input_tensor = np.expand_dims(arr, axis=0)
    interpreter.set_tensor(input_details[0]["index"], input_tensor)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]["index"])[0]

    out_scale, out_zero_point = output_details[0]["quantization"]
    if not np.issubdtype(preds.dtype, np.floating) and out_scale and out_scale > 0:
        preds = (preds.astype(np.float32) - out_zero_point) * out_scale
    return preds.astype(np.float32)

interpreter, class_names = load_model_and_classes()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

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

    is_leaf, leaf_ratio, reason = analyze_leaf_likeliness(image)

    with col2:
        st.subheader("Diagnosis Results")
        if not is_leaf:
            st.error(f"🚫 Rejected: Image does not look like a plant leaf. {reason}")
            st.caption("Upload a close-up photo of a single leaf against a simple background.")
            continue

        preds = run_tflite_inference(interpreter, input_details, output_details, image)
        top3_indices = np.argsort(preds)[::-1][:3]
        top1_conf = float(preds[top3_indices[0]]) * 100
        top2_conf = float(preds[top3_indices[1]]) * 100 if len(top3_indices) > 1 else 0.0
        margin = top1_conf - top2_conf

        if top1_conf < MIN_CONFIDENCE or margin < MIN_MARGIN:
            st.warning(
                f"⚠️ Rejected as uncertain (Top: {top1_conf:.1f}%, Margin: {margin:.1f}%, "
                f"Foliage: {leaf_ratio * 100:.1f}%). Try a closer, clearer leaf photo."
            )
            continue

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
