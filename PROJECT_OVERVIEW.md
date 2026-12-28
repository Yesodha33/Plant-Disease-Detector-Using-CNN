# 🌿 Plant Disease Detector Using CNN

A lightweight deep learning web application built with **TensorFlow Lite** and **Streamlit** to detect crop diseases from leaf images across **38 plant and disease classes** (PlantVillage dataset).

## 🚀 Features
* **Lightweight Edge Model:** Uses a quantized **MobileNetV3-Large** TensorFlow Lite model (`plant_model.tflite`, ~3.2 MB) for fast CPU inference on both desktop and mobile browsers.
* **Field-Condition Robustness:** Trained with synthetic blur, shadows, lighting shifts, sensor noise, and JPEG compression, achieving **97.95% top-1 accuracy** and a **0.980 macro F1 score** on blurred stress-test images.
* **Multi-Image & Camera Input:** Supports batch uploading multiple leaf photos (`JPG`, `PNG`, `WEBP`) across different crops at once, as well as live smartphone/webcam capture.
* **Clear Diagnosis Breakdown:** Separates predictions into **Crop** and **Condition**, filters out near-zero noise (`<0.1%`), and displays a low-confidence warning (`<70%`) for cluttered backgrounds.

## 📂 Project Structure
```text
├── app.py                        # Streamlit web application (multi-image & camera UI)
├── plant_disease_final.py        # MobileNetV3-Large model training & evaluation script
├── plant_model.tflite            # Exported lightweight TFLite model (~3.2 MB)
├── best.keras                    # Full-precision Keras model checkpoint
├── classes.json                  # Ordered list of 38 crop disease classes
├── requirements.txt              # Python dependencies for deployment
├── confusion_clean_test.csv      # 38x38 confusion matrix (clean test set)
├── confusion_blurred_test.csv    # 38x38 confusion matrix (blurred test set)
├── confusion_dim_test.csv        # 38x38 confusion matrix (low-light test set)
├── PROJECT_OVERVIEW.md           # Complete project overview, dataset metrics & author info
└── README.md                     # Project documentation
```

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

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   Open the local URL shown in your terminal (usually `http://localhost:8501`).

## ☁️ Deployment
This repository is ready for deployment on **Streamlit Community Cloud**:
1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io).
2. Select `Yesodha33/Plant-Disease-Detector-Using-CNN`, set branch to `main`, and set `app.py` as the main file path.
3. Click **Deploy**.

## 📊 Dataset, Training & Evaluation Highlights
* **Dataset:** PlantVillage Color Dataset (**38 classes** across **14 crop species**).
* **Image Counts & Split:** ~**23,000 deduplicated images** (`MAX_PER_CLASS = 700`, filtered via MD5 hashing to prevent duplicate leakage), split via stratified sampling into **70% Training** (~16,100 class-balanced images), **15% Validation** (~3,450 images), and **15% Unseen Test** (~3,450 images) sets.
* **Backbone Architecture:** MobileNetV3-Large (`224 × 224` RGB input, ImageNet pretrained weights).
* **Training Strategy:** Two-stage transfer learning (3 head warmup epochs at `1e-3` LR + 10 fine-tuning epochs on the top 60 layers at `1e-4` LR) with synthetic field augmentations and dynamic-range TFLite quantization (`tf.lite.Optimize.DEFAULT`).
* **Evaluation Across 3 Test Conditions:**
  * **Clean Test Set (`confusion_clean_test.csv`):** Standard sharp test images
  * **Blurred Test Set (`confusion_blurred_test.csv`):** **97.95% Top-1 Accuracy** | **0.980 Macro F1**
  * **Dim / Low-Light Test Set (`confusion_dim_test.csv`):** 50% brightness stress test

## 👩‍💻 Author
* **R. Yesodha** — [GitHub (@Yesodha33)](https://github.com/Yesodha33)
* **Repository:** [Plant-Disease-Detector-Using-CNN](https://github.com/Yesodha33/Plant-Disease-Detector-Using-CNN)
