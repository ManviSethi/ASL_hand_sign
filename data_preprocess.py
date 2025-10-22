import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(data_dir, img_size=(224,224), test_size=0.2, random_state=42):
    """
    Load images from directory, preprocess them, and split into training and validation sets.

    Parameters:
    - data_dir: str, path to the directory containing images organized in subdirectories by class.
    - img_size: tuple, target size for resizing images.
    - test_size: float, proportion of the dataset to include in the validation split.
    - random_state: int, random seed for reproducibility.

    Returns:
    - train_generator: ImageDataGenerator, generator for training data.
    - val_generator: ImageDataGenerator, generator for validation data.
    - class_indices: dict, mapping of class names to class indices.
    """
    
    # Initialize separate ImageDataGenerators for training and validation
    # This approach avoids the TensorFlow graph mode error
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=test_size  # Use validation_split instead of manual splitting
    )

    # Create training generator
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=32,
        class_mode='categorical',
        subset='training',  # Specify this is the training set
        shuffle=True,
        seed=random_state
    )

    # Create validation generator
    val_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=32,
        class_mode='categorical',
        subset='validation',  # Specify this is the validation set
        shuffle=True,
        seed=random_state
    )

    # Get class indices (same for both generators)
    class_indices = train_generator.class_indices

    return train_generator, val_generator, class_indices

if __name__ == "__main__":
    data_dir = r'D:\PROJECTS\asl\asl_alphabet_train\asl_alphabet_train'  # Replace with your data directory
    train_gen, val_gen, class_indices = load_and_preprocess_data(data_dir)
    print("Class Indices:", class_indices)