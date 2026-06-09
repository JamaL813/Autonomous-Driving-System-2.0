import os
import cv2
import numpy as np
import tensorflow as tf
import random
import re
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint

# --- 1. DATA PREPARATION ---
xs = []
ys = []

# Update these to your ACTUAL folder names
DATA_DIR = "dataset"
DATA_FILE = os.path.join(DATA_DIR, "data.csv")

print(f"Loading dataset from: {DATA_FILE}")

if not os.path.exists(DATA_FILE):
    print("ERROR: data.csv not found!")
    exit()

with open(DATA_FILE) as f:
    for line in f:
        # Handles commas, spaces, and tabs automatically
        parts = re.split(r'[,\s]+', line.strip())
        if len(parts) >= 2:
            img_path = os.path.join(DATA_DIR, parts[0])
            if os.path.exists(img_path):
                xs.append(img_path)
                # Convert degrees to radians
                ys.append(float(parts[1]) * np.pi / 180)

# Shuffle the dataset so the model doesn't memorize the road sequence
combined = list(zip(xs, ys))
random.shuffle(combined)
xs, ys = zip(*combined)

# 80/20 Train/Validation Split
num_images = len(xs)
train_xs = xs[:int(num_images * 0.8)]
train_ys = ys[:int(num_images * 0.8)]
val_xs = xs[-int(num_images * 0.2):]
val_ys = ys[-int(num_images * 0.2):]

num_train_images = len(train_xs)
num_val_images = len(val_xs)

def load_batch(x_src, y_src, pointer, batch_size):
    x_out, y_out = [], []
    for i in range(batch_size):
        idx = (pointer + i) % len(x_src)
        img = cv2.imread(x_src[idx])
        if img is None: continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Crop the top (sky) and bottom (hood) to focus on the road
        img = img[-150:, :]
        img = cv2.resize(img, (200, 66))

        x_out.append(img / 255.0) # Normalization
        y_out.append([y_src[idx]])
    return np.array(x_out), np.array(y_out)

# Generator to feed the model continuously
def data_generator(x_list, y_list, b_size):
    i = 0
    while True:
        batch_x, batch_y = load_batch(x_list, y_list, i, b_size)
        yield batch_x, batch_y
        i = (i + b_size) % len(x_list)

# --- 2. THE NVIDIA MODEL ---
def build_nvidia_model():
    model = Sequential([
        Conv2D(24, (5, 5), strides=(2, 2), activation='elu', input_shape=(66, 200, 3)),
        Conv2D(36, (5, 5), strides=(2, 2), activation='elu'),
        Conv2D(48, (5, 5), strides=(2, 2), activation='elu'),
        Conv2D(64, (3, 3), activation='elu'),
        Conv2D(64, (3, 3), activation='elu'),
        Flatten(),
        Dropout(0.5),
        Dense(100, activation='elu'),
        Dense(50, activation='elu'),
        Dense(10, activation='elu'),
        Dense(1) # Predicts the steering angle
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# --- 3. TRAINING CONFIGURATION ---
model = build_nvidia_model()
batch_size = 64
epochs = 10  # Set to 10 or more for a smart model

checkpoint_path = "checkpoints/model.ckpt"
checkpoint_dir = os.path.dirname(checkpoint_path)
if not os.path.exists(checkpoint_dir):
    os.makedirs(checkpoint_dir)

cp_callback = ModelCheckpoint(filepath=checkpoint_path,
                              save_weights_only=True,
                              save_best_only=True,
                              verbose=1)

# --- 4. EXECUTION ---
steps_per_epoch = num_train_images // batch_size
val_steps = num_val_images // batch_size

print(f"Starting Training: {num_train_images} train images, {num_val_images} val images.")

model.fit(
    data_generator(train_xs, train_ys, batch_size),
    steps_per_epoch=steps_per_epoch,
    epochs=epochs,
    validation_data=data_generator(val_xs, val_ys, batch_size),
    validation_steps=val_steps,
    callbacks=[cp_callback],
    verbose=1
)

print(f"Full training complete. Model saved in: {checkpoint_path}")