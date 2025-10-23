import tensorflow as tf
import cv2
import numpy as np
import pickle
from flask import Flask, request, jsonify
from flask_cors import CORS  # To allow our HTML file to talk to the API
from PIL import Image
import io

# --- Initialize Flask App ---
app = Flask(__name__)
# Allow requests from our HTML file
CORS(app) 

# --- Load the Model and Encoder ---
model = tf.keras.models.load_model('skin_model.keras')
with open('skin_encoder.pkl', 'rb') as f:
    encoder = pickle.load(f)
class_names = encoder.classes_

# Define image size
IMG_WIDTH = 100
IMG_HEIGHT = 75

# --- Image Pre-processing Function ---
def preprocess_image(image):
    img_array = np.array(image)
    if img_array.ndim == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    img_resized = cv2.resize(img_bgr, (IMG_WIDTH, IMG_HEIGHT))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb.astype('float32') / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    return img_batch

# --- Define API Endpoint ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    try:
        # Read the image file
        image = Image.open(file.stream).convert('RGB')
        
        # Pre-process the image
        processed_image = preprocess_image(image)
        
        # Make Prediction
        prediction_probs = model.predict(processed_image)[0]
        
        top_prediction_index = np.argmax(prediction_probs)
        top_prediction_label = class_names[top_prediction_index]
        top_prediction_confidence = float(prediction_probs[top_prediction_index] * 100)

        # Create a dictionary of all probabilities
        all_probs = {class_names[i]: float(prediction_probs[i] * 100) for i in range(len(class_names))}
        
        # Send back the result as JSON
        return jsonify({
            'diagnosis': top_prediction_label,
            'confidence': top_prediction_confidence,
            'all_probabilities': all_probs
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# --- Run the App ---
if __name__ == '__main__':
    # We need to install flask_cors first: pip install flask-cors
    app.run(debug=True, port=5000)