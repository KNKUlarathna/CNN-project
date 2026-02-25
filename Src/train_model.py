import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import cv2


# ====== DATASET PATHS ======
train_path = r"D:\CNN_dataset\train"
val_path   = r"D:\CNN_dataset\test"

# ====== LOAD DATASETS ======
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=(48, 48),
    batch_size=64,
    color_mode="grayscale"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_path,
    image_size=(48, 48),
    batch_size=64,
    color_mode="grayscale"
)

class_names = train_ds.class_names
y_train = np.concatenate([y for x, y in train_ds], axis=0)

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(enumerate(class_weights))

# ====== NORMALIZATION ======
normalization_layer = layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# ====== BUILD MODEL ======



model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(7, activation='softmax')
])

# ====== COMPILE ======
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ====== TRAIN ======
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=25 ,
    class_weight=class_weights
)

# ====== SAVE MODEL ======
model.save("models/emotion_model.h5")

print("Training Complete and Model Saved.")


# assistance functions 

def clahe_enhance(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return enhanced