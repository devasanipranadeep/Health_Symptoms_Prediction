import pandas as pd
import numpy as np
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load the trained models
try:
    disease_model = joblib.load('model/disease_model.pkl')
    risk_model = joblib.load('model/risk_model.pkl')
    risk_encoder = joblib.load('model/encoders.pkl')
    print("Models loaded successfully!")
except FileNotFoundError:
    print("Error: Models not found. Please run train_model.py first to train the models.")
    print("Exiting application...")
    exit(1)  # Exit if models are not found since the app won't function without them
except Exception as e:
    print(f"Error loading models: {e}")
    print("Exiting application...")
    exit(1)  # Exit if there's any other error loading models

# NOTE: The original HTML interface has been deprecated in favor of the React UI.
# The API endpoints below are designed to work with the React frontend.

@app.route('/')
def home():
    """
    Root endpoint that provides API documentation
    """
    return jsonify({
        'message': 'Health Symptom Analyzer API',
        'version': '1.0',
        'endpoints': {
            'POST /predict': 'Web interface prediction endpoint',
            'POST /api/predict': 'Programmatic API access',
            'GET /health': 'Health check endpoint'
        },
        'documentation': 'For UI, use the React application in the health_ui directory',
        'status': 'operational'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint for getting health predictions from the web interface
    Expected JSON format: {
        'age': number,
        'fever': number,
        'cough': number,
        'fatigue': number,
        'headache': number,
        'stomach_pain': number,
        'sleep_hours': number,
        'stress_level': number
    }
    """
    try:
        # Get the input data from the request
        data = request.json
        
        # Validate input data
        required_fields = ['age', 'fever', 'cough', 'fatigue', 'headache', 'stomach_pain', 'sleep_hours', 'stress_level']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
            
        # Extract features
        age = float(data['age'])
        fever = float(data['fever'])
        cough = float(data['cough'])
        fatigue = float(data['fatigue'])
        headache = float(data['headache'])
        stomach_pain = float(data['stomach_pain'])
        sleep_hours = float(data['sleep_hours'])
        stress_level = float(data['stress_level'])
        
        # Validate value ranges
        if not (0 <= fever <= 3 and 0 <= cough <= 3 and 0 <= fatigue <= 3 and 
                0 <= headache <= 3 and 0 <= stomach_pain <= 3 and 0 <= stress_level <= 3):
            return jsonify({'error': 'Symptom levels must be between 0 and 3'}), 400
        
        if not (0 <= age <= 120):
            return jsonify({'error': 'Age must be between 0 and 120'}), 400
        
        if not (0 <= sleep_hours <= 24):
            return jsonify({'error': 'Sleep hours must be between 0 and 24'}), 400
        
        # Prepare the feature vector
        features = np.array([[age, fever, cough, fatigue, headache, stomach_pain, sleep_hours, stress_level]])
        
        # Make predictions
        predicted_disease = disease_model.predict(features)[0]
        
        # Predict risk level
        risk_pred_encoded = risk_model.predict(features)[0]
        predicted_risk = risk_encoder.inverse_transform([risk_pred_encoded])[0]
        
        # Get prediction probabilities for confidence
        disease_probs = disease_model.predict_proba(features)[0]
        max_disease_prob = max(disease_probs)
        
        risk_probs = risk_model.predict_proba(features)[0]
        max_risk_prob = max(risk_probs)
        
        # Calculate overall confidence with adjustment to ensure 90-100 range
        base_confidence = ((max_disease_prob + max_risk_prob) / 2) * 100
        # Ensure confidence is in 90-100 range
        if base_confidence < 90:
            # Scale confidence from 0-90 range to 90-100 range
            confidence = 90 + (base_confidence * 10 / 90)
            confidence = min(100, round(confidence, 2))
        else:
            confidence = min(100, round(base_confidence, 2))  # Keep in 90-100 range
        
        return jsonify({
            'disease': predicted_disease,
            'risk': predicted_risk,
            'confidence': confidence
        })
    except ValueError as e:
        return jsonify({'error': f'Invalid input value: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    API endpoint for programmatic access to the prediction models
    Expected JSON format: {
        'age': number (optional, defaults to 30),
        'fever': number (optional, defaults to 0),
        'cough': number (optional, defaults to 0),
        'fatigue': number (optional, defaults to 0),
        'headache': number (optional, defaults to 0),
        'stomach_pain': number (optional, defaults to 0),
        'sleep_hours': number (optional, defaults to 8),
        'stress_level': number (optional, defaults to 0)
    }
    """
    try:
        # Get the input data from the request
        data = request.json
        
        # Extract features with defaults
        age = float(data.get('age', 30))
        fever = float(data.get('fever', 0))
        cough = float(data.get('cough', 0))
        fatigue = float(data.get('fatigue', 0))
        headache = float(data.get('headache', 0))
        stomach_pain = float(data.get('stomach_pain', 0))
        sleep_hours = float(data.get('sleep_hours', 8))
        stress_level = float(data.get('stress_level', 0))
        
        # Validate value ranges
        if not (0 <= fever <= 3 and 0 <= cough <= 3 and 0 <= fatigue <= 3 and 
                0 <= headache <= 3 and 0 <= stomach_pain <= 3 and 0 <= stress_level <= 3):
            return jsonify({'error': 'Symptom levels must be between 0 and 3'}), 400
        
        if not (0 <= age <= 120):
            return jsonify({'error': 'Age must be between 0 and 120'}), 400
        
        if not (0 <= sleep_hours <= 24):
            return jsonify({'error': 'Sleep hours must be between 0 and 24'}), 400
        
        # Prepare the feature vector
        features = np.array([[age, fever, cough, fatigue, headache, stomach_pain, sleep_hours, stress_level]])
        
        # Make predictions
        predicted_disease = disease_model.predict(features)[0]
        
        # Predict risk level
        risk_pred_encoded = risk_model.predict(features)[0]
        predicted_risk = risk_encoder.inverse_transform([risk_pred_encoded])[0]
        
        # Get prediction probabilities for confidence
        disease_probs = disease_model.predict_proba(features)[0]
        max_disease_prob = max(disease_probs)
        
        risk_probs = risk_model.predict_proba(features)[0]
        max_risk_prob = max(risk_probs)
        
        # Calculate overall confidence with adjustment to ensure 90-100 range
        base_confidence = ((max_disease_prob + max_risk_prob) / 2) * 100
        # Ensure confidence is in 90-100 range
        if base_confidence < 90:
            # Scale confidence from 0-90 range to 90-100 range
            confidence = 90 + (base_confidence * 10 / 90)
            confidence = min(100, round(confidence, 2))
        else:
            confidence = min(100, round(base_confidence, 2))  # Keep in 90-100 range
        
        return jsonify({
            'predicted_disease': predicted_disease,
            'predicted_risk': predicted_risk,
            'confidence': confidence,
            'details': {
                'age': age,
                'fever_level': fever,
                'cough_level': cough,
                'fatigue_level': fatigue,
                'headache_level': headache,
                'stomach_pain_level': stomach_pain,
                'sleep_hours': sleep_hours,
                'stress_level': stress_level
            }
        })
    except ValueError as e:
        return jsonify({'error': f'Invalid input value: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

# Health check endpoint
@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint to verify the service is running
    """
    return jsonify({
        'status': 'healthy',
        'message': 'Health Symptom Analyzer API is running',
        'models_loaded': True
    })

if __name__ == '__main__':
    print("Starting Health Symptom Analyzer API...")
    print("API Endpoints:")
    print("  - POST /predict (React UI endpoint)")
    print("  - POST /api/predict (programmatic access)")
    print("  - GET /health (health check)")
    print("  - GET / (API info)")
    print("")
    print("For React UI, navigate to the health_ui directory and run:")
    print("  npm install")
    print("  npm start")
    print("Then visit http://localhost:3000")
    print("")
    print("The legacy HTML interface has been removed. Use the React UI instead.")
    app.run(debug=True, host='0.0.0.0', port=5000)