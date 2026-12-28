# 🌿 Plant Disease Detection from Field Images

A lightweight deep learning application built with **MobileNetV3-Large**, **TensorFlow Lite**, and **Streamlit** to classify crop diseases across **38 plant and disease classes** (14 crop species) from the [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset).

## 🚀 Key Features
* **Lightweight Edge Architecture:** Uses a **MobileNetV3-Large** backbone exported with dynamic-range quantization (`plant_model.tflite`) for fast CPU inference on desktop and mobile browsers.
* **Field-Condition Robustness:** Trained with synthetic field augmentations—random flips, rotation, zoom, brightness/contrast/gamma shifts, directional shadows, Gaussian & motion blur, sensor noise, and JPEG compression—to handle real-world smartphone photos.
* **Leak-Free Balanced Training Pipeline:** Deduplicates images via MD5 hashing, caps sampling at 700 images per class (~23,000 images total), applies a stratified 70/15/15 train/validation/test split, and balances minority classes during training.
* **Interactive Web & Mobile App (`app.py`):** Supports both image uploads (`JPG`, `PNG`, `WEBP`) and live smartphone/webcam capture, displaying the top 3 predictions with confidence bars and a `<70%` low-confidence warning.

## 📂 Project Structure
```text
├── app.py                # Streamlit web application for live & uploaded leaf inference
├── plant_model.tflite    # Quantized MobileNetV3-Large TensorFlow Lite model
├── classes.json          # Ordered list of all 38 crop & disease class labels
├── requirements.txt      # Python dependencies for local and cloud deployment
└── README.md             # Project documentation
```

## 🧠 Model & Training Overview
* **Backbone:** `MobileNetV3Large` (ImageNet pretrained weights, `224 × 224` RGB input)
* **Classification Head:** `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(38, softmax)`
* **Two-Stage Transfer Learning:**
  1. **Head Training (3 epochs):** Frozen backbone (`Adam`, `lr=1e-3`)
  2. **Fine-Tuning (10 epochs):** Top 60 backbone layers unfrozen (`Adam`, `lr=1e-4`) with `ReduceLROnPlateau` and `EarlyStopping`
* **Stress-Test Evaluation (Blurred Test Set):** **97.95% Top-1 Accuracy** | **0.980 Macro F1** (exceeding the 90% target)

## 🛠️ Installation & Local Setup
1. **Clone the repository:**
   ```bash
   git clone https://github.com/Yesodha33/Plant-Disease-Detector-Using-CNN.git
   cd Plant-Disease-Detector-Using-CNN
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   Open the local URL displayed in your terminal (default: `http://localhost:8501`).

## ☁️ Cloud Deployment (Streamlit Community Cloud)
1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with your GitHub account.
2. Click **Create app**, select `Yesodha33/Plant-Disease-Detector-Using-CNN`, and set the main file path to `app.py`.
3. Click **Deploy** to generate a public URL accessible from any smartphone or computer.

## 📚 Dataset Citation
Dataset sourced from **PlantVillage** (Mohanty et al., 2016):
> Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using deep learning for image-based plant disease detection*. Frontiers in Plant Science, 7, 1419.
