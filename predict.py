import os
import json
import tkinter as tk
from tkinter import filedialog
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "plant_model.tflite")
CLASSES_PATH = os.path.join(BASE_DIR, "classes.json")

with open(CLASSES_PATH, "r") as f:
    class_names = json.load(f)

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
IMAGE_PATH = filedialog.askopenfilename(
    title="Select a Leaf Image",
    filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
)

if not IMAGE_PATH:
    print("No image selected.")
    exit()

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

_, height, width, _ = input_details[0]["shape"]
input_dtype = input_details[0]["dtype"]

img = tf.keras.utils.load_img(IMAGE_PATH, target_size=(height, width))
img_array = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0).astype(input_dtype)

interpreter.set_tensor(input_details[0]["index"], img_array)
interpreter.invoke()
preds = interpreter.get_tensor(output_details[0]["index"])[0]

top_idx = int(np.argmax(preds))
confidence = float(preds[top_idx]) * 100
label = class_names[top_idx] if isinstance(class_names, list) else class_names[str(top_idx)]

print(f"\nImage: {os.path.basename(IMAGE_PATH)}")
print(f"Predicted Disease: {label}")
print(f"Confidence: {confidence:.2f}%")
