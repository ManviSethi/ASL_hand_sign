import os
import tensorflow as tf
from tensorflow.keras import models, layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt


# First, load and preprocess your data to get the correct number of classes
data_dir = r'D:\PROJECTS\asl\asl_alphabet_train\asl_alphabet_train'  # Replace with your data directory
train_gen, val_gen, class_indices = load_and_preprocess_data(data_dir)  
print("Class Indices:", class_indices)
# First, define the number of classes
# Either by loading data or setting it directly
num_classes = len(class_indices)  # Make sure class_indices is defined

# Load MobileNetV2 base (freeze it initially)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze pretrained weights

# Build the hybrid model
model = models.Sequential([
    base_model,  # Pretrained base

    # Custom CNN layers on top
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D(2, 2),

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')  # Using num_classes here
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# Make sure the necessary imports are included
import os
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

checkpoint_path = "model_checkpoints/best_model.h5"
os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
checkpoint = ModelCheckpoint(filepath=checkpoint_path,
                             monitor='val_accuracy',
                             save_best_only=True,
                             verbose=1)
early_stopping = EarlyStopping(monitor='val_accuracy',
                               patience=5,
                               restore_best_weights=True,
                               verbose=1)
history = model.fit(train_gen,
                    epochs=14,
                    validation_data=val_gen,
                    callbacks=[checkpoint, early_stopping])
model.save('asl_model.h5')
# Save the entire model to a HDF5 file
print("Model saved to asl_model.h5")
# Save the model architecture to a JSON file
model_json = model.to_json()
with open("asl_model.json", "w") as json_file:
    json_file.write(model_json)
print("Model architecture saved to asl_model.json")

# Fine-tune the whole model
fine_tune_history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5
)