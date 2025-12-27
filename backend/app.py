from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import joblib
import os
from train_model import train_and_analyze

app = Flask(__name__, static_folder='../static')
CORS(app)

MODEL_PATH = 'model_artifacts/dropout_model.pkl'

# Ensure static folder exists for serving plots
os.makedirs('../static/plots', exist_ok=True)

def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

@app.route('/predict', methods=['POST'])
def predict():
    global model
    if not model:
        model = load_model()
        if not model:
            return jsonify({'error': 'Model not trained yet'}), 500

    try:
        data = request.json
        # Expecting a dictionary matching the feature columns
        # We need to convert it to a DataFrame
        input_df = pd.DataFrame([data])
        
        # Predict probability
        prob = model.predict_proba(input_df)[0][1] # Probability of Class 1 (Dropout)
        prediction = model.predict(input_df)[0]
        
        return jsonify({
            'dropout_probability': float(prob),
            'prediction': int(prediction),
            'risk_level': 'High' if prob > 0.7 else 'Medium' if prob > 0.3 else 'Low'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/upload', methods=['POST'])
def upload_dataset():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file:
        filepath = os.path.join('../data', 'custom_data.csv')
        file.save(filepath)
        
        # Retrain model
        try:
            train_and_analyze(filepath)
            # Reload model
            global model
            model = load_model()
            return jsonify({'message': 'Model retrained successfully with new data'}), 200
        except Exception as e:
            return jsonify({'error': f'Training failed: {str(e)}'}), 500

@app.route('/plots/<path:filename>')
def serve_plots(filename):
    return send_from_directory('../static/plots', filename)

@app.route('/', methods=['GET'])
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/<path:filename>')
def serve_frontend(filename):
    if filename in ['style.css', 'script.js', 'logo.png']: # specific files or extension check
        return send_from_directory('../frontend', filename)
    return "File not found", 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)
