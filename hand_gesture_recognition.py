import os
import tensorflow as tf
from tensorflow.keras import layers, models
import cv2
import numpy as np
import random
from sklearn.model_selection import train_test_split

# -----------------------------
# Dataset paths
# -----------------------------
DATASET_DIR = r"C:\Users\natha\OneDrive\Desktop\prodigy 04\data\leapgestrecog\leapGestRecog"  # top folder with gesture folders
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

# -----------------------------
# Load images from nested folders
# -----------------------------
def load_images_from_nested_folders(base_dir, img_size=(128,128)):
    X = []
    y = []
    class_names = sorted(os.listdir(base_dir))
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    for gesture in class_names:
        gesture_dir = os.path.join(base_dir, gesture)
        if not os.path.isdir(gesture_dir):
            continue
        # Iterate through all subfolders (user1, user2, ...)
        for user_folder in os.listdir(gesture_dir):
            user_dir = os.path.join(gesture_dir, user_folder)
            if not os.path.isdir(user_dir):
                continue
            # Iterate all images in subfolder
            for img_file in os.listdir(user_dir):
                img_path = os.path.join(user_dir, img_file)
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, img_size)
                    X.append(img)
                    y.append(class_to_idx[gesture])
                except Exception as e:
                    print("Error loading image:", img_path, e)
    X = np.array(X, dtype="float32") / 255.0
    y = np.array(y)
    return X, y, class_names

# Load dataset
X, y, class_names = load_images_from_nested_folders(DATASET_DIR, IMG_SIZE)
print(f"Total images: {len(X)}, Classes: {class_names}")

# Split into train/validation
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Build Model
# -----------------------------
num_classes = len(class_names)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# -----------------------------
# Save Model
# -----------------------------
model.save("hand_gesture_model.h5")
print("Model saved as hand_gesture_model.h5")

# -----------------------------
# Real-time Webcam Prediction
# -----------------------------
def predict_gesture(frame, model, class_names):
    img = cv2.resize(frame, IMG_SIZE)
    img = np.expand_dims(img, axis=0) / 255.0
    preds = model.predict(img, verbose=0)
    idx = np.argmax(preds)
    return class_names[idx], np.max(preds)

cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    gesture, conf = predict_gesture(frame, model, class_names)
    cv2.putText(frame, f"{gesture} ({conf*100:.1f}%)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Hand Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
