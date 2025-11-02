# app.py
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import base64
from io import BytesIO
from PIL import Image
import os

app = Flask(__name__)
CORS(app)

# Load the model and emotions
try:
    model = tf.keras.models.load_model('facial_expression_model.h5')
    with open('emotions.txt', 'r') as f:
        emotions = [line.strip() for line in f.readlines()]
except:
    # Fallback emotions in case model isn't trained yet
    emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    print("Warning: Using fallback emotions. Train the model first for accurate predictions.")

def preprocess_image(image):
    # Convert to grayscale
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Resize to 48x48
    image = cv2.resize(image, (48, 48))
    
    # Normalize pixel values
    image = image / 255.0
    
    # Reshape for model input
    image = image.reshape(1, 48, 48, 1)
    
    return image

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        
        # Read and preprocess image
        image = Image.open(file.stream)
        image = np.array(image)
        
        processed_image = preprocess_image(image)
        
        # Make prediction
        predictions = model.predict(processed_image)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        result = {
            'emotion': emotions[predicted_class],
            'confidence': confidence,
            'all_predictions': {
                emotion: float(confidence) 
                for emotion, confidence in zip(emotions, predictions[0])
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict')
def demo():
    # Demo endpoint that returns a mock prediction
    # Remove this in production after training your model
    import random
    mock_emotion = random.choice(emotions)
    mock_confidence = round(random.uniform(0.7, 0.95), 2)
    
    result = {
        'emotion': mock_emotion,
        'confidence': mock_confidence,
        'all_predictions': {
            emotion: round(random.uniform(0, 0.3), 2) for emotion in emotions
        },
        'note': 'This is a demo prediction. Train the model for real predictions.'
    }
    result['all_predictions'][mock_emotion] = mock_confidence
    
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)