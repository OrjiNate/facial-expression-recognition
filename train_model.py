# train_model.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

def load_fer2013(data_path='fer2013.csv'):
    """
    Load and preprocess FER2013 dataset
    """
    print("Loading FER2013 dataset...")
    
    # Read the CSV file
    data = pd.read_csv(data_path)
    
    # Extract pixels and emotions
    pixels = data['pixels'].tolist()
    emotions = data['emotion'].values
    
    # Emotion labels mapping
    emotion_labels = {
        0: 'angry',
        1: 'disgust', 
        2: 'fear',
        3: 'happy',
        4: 'sad',
        5: 'surprise',
        6: 'neutral'
    }
    
    # Convert pixels to images
    images = []
    for pixel_sequence in pixels:
        # Convert string of pixels to numpy array
        pixels_array = np.array(pixel_sequence.split(' '), dtype='float32')
        # Reshape to 48x48 grayscale image
        image = pixels_array.reshape(48, 48)
        images.append(image)
    
    images = np.array(images)
    emotions = np.array(emotions)
    
    # Normalize pixel values
    images = images / 255.0
    
    # Add channel dimension
    images = images.reshape(-1, 48, 48, 1)
    
    # Convert emotions to categorical
    emotions_categorical = keras.utils.to_categorical(emotions, 7)
    
    print(f"Dataset loaded: {len(images)} images")
    print(f"Image shape: {images.shape}")
    
    return images, emotions_categorical, emotion_labels

def create_improved_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Create an improved CNN model for facial expression recognition
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Fully Connected Layers
        layers.Flatten(),
        layers.Dense(1024, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """
    Main training function
    """
    # Load data
    X, y, emotion_labels = load_fer2013('fer2013.csv')
    
    # Split the data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=np.argmax(y, axis=1)
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=np.argmax(y_temp, axis=1)
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create model
    model = create_improved_model()
    
    # Display model architecture
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=10,
            min_lr=1e-7
        ),
        keras.callbacks.ModelCheckpoint(
            'best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
    ]
    
    # Data augmentation
    datagen = keras.preprocessing.image.ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )
    
    # Train the model
    print("Starting training...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=64),
        epochs=100,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate the model
    print("Evaluating model...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Save the final model
    model.save('facial_expression_model.h5')
    print("Model saved as 'facial_expression_model.h5'")
    
    # Save emotion labels
    with open('emotions.txt', 'w') as f:
        for idx, emotion in emotion_labels.items():
            f.write(f"{emotion}\n")
    
    print("Emotion labels saved as 'emotions.txt'")
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Training history plot saved as 'training_history.png'")
    
    return model, emotion_labels

if __name__ == "__main__":
    # Check if dataset exists
    if not os.path.exists('fer2013.csv'):
        print("Error: fer2013.csv not found!")
        print("Please make sure the FER2013 dataset is in the same directory as this script.")
        print("You can download it from: https://www.kaggle.com/datasets/msambare/fer2013")
    else:
        train_model()