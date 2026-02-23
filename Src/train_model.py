import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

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


data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))

# ====== NORMALIZATION ======
normalization_layer = layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# ====== BUILD MODEL ======
model = keras.Sequential([
    layers.Input(shape=(48, 48, 1)),

    layers.Conv2D(32, (3,3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(256, (3,3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(7, activation='softmax')
])

# ====== COMPILE ======
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


early_stop = keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True
)

checkpoint = keras.callbacks.ModelCheckpoint(
    "models/best_emotion_model.h5",
    monitor='val_accuracy',
    save_best_only=True
)

# ====== TRAIN ======
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[early_stop, checkpoint]
)

# ====== SAVE MODEL ======
model.save("models/emotion_model.h5")

print("Training Complete and Model Saved.")