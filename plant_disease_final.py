"""
Plant Disease Detection from Field Images
Lightweight CNN (MobileNetV3-Large), PlantVillage colour images, 38 classes.
Works in Google Colab (paste into one cell) or as: python plant_disease_final.py
Only the SETTINGS block below needs editing.
"""
import hashlib, json, pathlib, subprocess
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# ---------------------------------------------------------------- SETTINGS
MODE = "train"          # "train" or "predict"
DATA_DIR = "PlantVillage-Dataset/raw/color"   # folder holding the class folders
FIELD_DIR = None        # optional: your own phone photos, same folder names
IMAGE_PATH = "leaf.jpg" # photo used when MODE = "predict"
QUICK_TEST = False      # True = 1 + 1 epochs, only to check that all runs
HEAD_EPOCHS = 1 if QUICK_TEST else 5
FINE_EPOCHS = 1 if QUICK_TEST else 20
WEIGHTS = "imagenet"    # pretrained starting weights
# -------------------------------------------------------------------------

IMG_SIZE = 224          # input resolution of the network
BATCH = 32
SEED = 42               # makes the split and shuffling repeatable
AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------- 1. DATA
def list_images(data_dir, class_names=None):
    """Return file paths, integer labels and class names."""
    root = pathlib.Path(data_dir)
    if class_names is None:
        class_names = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths, labels, seen = [], [], set()
    for idx, name in enumerate(class_names):
        for f in sorted((root / name).glob("*")):
            if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            # Skip exact duplicates, so one file cannot be in both train and test
            digest = hashlib.md5(f.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            paths.append(str(f))
            labels.append(idx)
    return np.array(paths), np.array(labels), class_names


def stratified_split(labels, val=0.15, test=0.15):
    """Split each class separately so all three sets have the same class mix."""
    rng = np.random.default_rng(SEED)
    train_i, val_i, test_i = [], [], []
    for c in np.unique(labels):
        i = rng.permutation(np.where(labels == c)[0])
        n_val, n_test = int(len(i) * val), int(len(i) * test)
        val_i += list(i[:n_val])
        test_i += list(i[n_val:n_val + n_test])
        train_i += list(i[n_val + n_test:])
    return rng.permutation(train_i), np.array(val_i), np.array(test_i)


def load_image(path, label):
    """Read one image and resize it. Pixel values stay in the range 0-255."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=3,
                             expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img, label


# ---------------------------------------------------------------- 2. AUGMENTATION
# Geometric changes: the leaf can be at any angle and distance from the phone
geometric = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom((-0.25, 0.15)),
    layers.RandomTranslation(0.1, 0.1),
])


def blur(img, sigma):
    """Gaussian blur, imitating an out-of-focus camera."""
    x = tf.range(-3, 4, dtype=tf.float32)
    g = tf.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g /= tf.reduce_sum(g)
    kernel = tf.tile(tf.tensordot(g, g, axes=0)[:, :, None, None], [1, 1, 3, 1])
    padded = tf.pad(img[None], [[0, 0], [3, 3], [3, 3], [0, 0]], "REFLECT")
    return tf.nn.depthwise_conv2d(padded, kernel, [1, 1, 1, 1], "VALID")[0]


def motion_blur(img):
    """Horizontal or vertical streak, imitating a shaking hand."""
    k = tf.ones((1, 7, 3, 1)) / 7.0
    if tf.random.uniform(()) < 0.5:
        k = tf.transpose(k, [1, 0, 2, 3])
    return tf.nn.depthwise_conv2d(img[None], k, [1, 1, 1, 1], "SAME")[0]


def field_augment(img, label):
    """Apply random field conditions to one training image."""
    img = geometric(img[None], training=True)[0] / 255.0

    # Lighting: sun, cloud, evening colour casts
    img = tf.image.random_brightness(img, 0.25)
    img = tf.image.random_contrast(img, 0.7, 1.3)
    img = tf.image.random_saturation(img, 0.7, 1.3)
    img = tf.image.random_hue(img, 0.03)   # kept small: colour is a disease clue
    img = tf.clip_by_value(img, 0.0, 1.0)
    img = img ** tf.random.uniform((), 0.7, 1.5)          # exposure (gamma)

    # Shadow: darken one side of the picture with a soft gradient
    if tf.random.uniform(()) < 0.3:
        ramp = tf.linspace(tf.random.uniform((), 0.4, 0.8), 1.0, IMG_SIZE)
        if tf.random.uniform(()) < 0.5:
            ramp = tf.reverse(ramp, [0])
        img *= ramp[None, :, None]

    # Blur: applied to some images only, so sharp detail is still learned
    r = tf.random.uniform(())
    if r < 0.2:
        img = blur(img, tf.random.uniform((), 0.5, 2.0))
    elif r < 0.35:
        img = motion_blur(img)

    # Sensor noise and JPEG compression (low light, messaging apps)
    img += tf.random.normal(tf.shape(img), stddev=tf.random.uniform((), 0.0, 0.03))
    img = tf.image.random_jpeg_quality(tf.clip_by_value(img, 0.0, 1.0), 50, 100)
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return img * 255.0, label


def make_dataset(paths, labels, training=False, corrupt=None):
    """Build an input pipeline. Augmentation is used for training only."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(field_augment, num_parallel_calls=AUTOTUNE)
    if corrupt:                                  # used for stress tests
        ds = ds.map(lambda x, y: (corrupt(x), y), num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH).prefetch(AUTOTUNE)


# ---------------------------------------------------------------- 3. MODEL
def build_model(num_classes, weights="imagenet"):
    """MobileNetV3-Large backbone plus a small classification head."""
    base = tf.keras.applications.MobileNetV3Large(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False,
        weights=weights, include_preprocessing=True)     # accepts 0-255 input
    base.trainable = False

    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)         # keeps BatchNorm statistics fixed
    x = layers.GlobalAveragePooling2D()(x)   # feature maps -> one vector
    x = layers.Dropout(0.3)(x)               # reduces overfitting
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# ---------------------------------------------------------------- 4. EVALUATION
def evaluate(model, ds, class_names, title):
    """Print top-1 accuracy, macro F1 and the weakest classes."""
    y_true, y_pred = [], []
    for x, y in ds:
        y_true += list(y.numpy())
        y_pred += list(np.argmax(model.predict_on_batch(x), axis=1))
    n = len(class_names)
    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=n).numpy()
    tp = np.diag(cm)
    f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    present = cm.sum(1) > 0                  # ignore classes with no test images
    acc = tp.sum() / cm.sum()
    print(f"\n{title}: top-1 accuracy {acc:.2%}, macro F1 {f1[present].mean():.3f}")
    for i in [i for i in np.argsort(f1) if present[i]][:5]:
        print(f"   weak class: {class_names[i]:45s} F1={f1[i]:.3f}")
    np.savetxt(f"confusion_{title.replace(' ', '_')}.csv", cm, fmt="%d", delimiter=",")
    return acc


# ---------------------------------------------------------------- 5. TRAINING
def get_data():
    """Use DATA_DIR if it exists; otherwise download PlantVillage."""
    if not pathlib.Path(DATA_DIR).is_dir():
        if DATA_DIR != "PlantVillage-Dataset/raw/color":
            raise SystemExit(f"Folder not found: {DATA_DIR}")
        print("Downloading PlantVillage (needs git and internet)...")
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/spMohanty/PlantVillage-Dataset"],
                       check=True)
    return DATA_DIR


def train():
    tf.keras.utils.set_random_seed(SEED)
    paths, labels, names = list_images(get_data())
    if len(names) < 10:
        raise SystemExit(f"Need at least 10 classes, found {len(names)}")
    tr, va, te = stratified_split(labels)
    print(f"{len(names)} classes | train {len(tr)} | val {len(va)} | test {len(te)}")

    train_ds = make_dataset(paths[tr], labels[tr], training=True)
    val_ds = make_dataset(paths[va], labels[va])
    test_ds = make_dataset(paths[te], labels[te])

    # Give rare diseases more weight (square root keeps the weights moderate)
    counts = np.bincount(labels[tr], minlength=len(names))
    weights = {i: float(np.sqrt(len(tr) / (len(names) * max(c, 1))))
               for i, c in enumerate(counts)}

    model, base = build_model(len(names), WEIGHTS)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint("best.keras", monitor="val_accuracy",
                                           save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.3),
    ]

    # Stage 1: train only the new classification head
    compile_model(model, 1e-3)
    model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS,
              class_weight=weights, callbacks=callbacks)

    # Stage 2: fine-tune the last 60 backbone layers with a small learning rate
    base.trainable = True
    for layer in base.layers[:-60]:
        layer.trainable = False
    compile_model(model, 1e-4)
    model.fit(train_ds, validation_data=val_ds, epochs=FINE_EPOCHS,
              class_weight=weights, callbacks=callbacks)

    # Final testing with the best checkpoint
    model = tf.keras.models.load_model("best.keras")
    json.dump(names, open("classes.json", "w"))
    acc = evaluate(model, test_ds, names, "clean test")
    print("90% target:", "MET" if acc >= 0.90 else "NOT MET")
    evaluate(model, make_dataset(paths[te], labels[te],
             corrupt=lambda x: blur(x, 1.5)), names, "blurred test")
    evaluate(model, make_dataset(paths[te], labels[te],
             corrupt=lambda x: x * 0.5), names, "dim test")

    # The most meaningful score: real phone photos never used in training
    if FIELD_DIR:
        fp, fl, _ = list_images(FIELD_DIR, names)
        evaluate(model, make_dataset(fp, fl), names, "field test")

    # Export a compressed model for use on a phone
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    pathlib.Path("plant_model.tflite").write_bytes(converter.convert())
    print("\nSaved best.keras, classes.json, plant_model.tflite")


# ---------------------------------------------------------------- 6. PREDICTION
def predict():
    """Show the three most likely classes for one photo."""
    model = tf.keras.models.load_model("best.keras")
    names = json.load(open("classes.json"))
    img, _ = load_image(IMAGE_PATH, 0)
    probs = model.predict(img[None], verbose=0)[0]
    for i in np.argsort(probs)[::-1][:3]:
        print(f"{names[i]:45s} {probs[i]:.1%}")


if __name__ == "__main__":
    train() if MODE == "train" else predict()
