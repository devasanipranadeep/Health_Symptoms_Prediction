# Health Symptom Prediction System

## Overview
The Health Symptom Prediction System is a machine learning-powered application that analyzes user-reported symptoms to predict potential diseases and assess health risk levels. The system combines a React frontend with a Flask backend to provide an intuitive interface for health assessment.

## Features
- Symptom-based disease prediction (5 categories: Allergy, Digestive, General Fatigue, Stress, Viral)
- Risk level assessment (High, Low, Medium)
- Real-time predictions with confidence scores
- Modern, responsive user interface
- Trained on 100,000 record dataset with high accuracy

## Architecture
- **Frontend**: React application with glass-morphism UI design
- **Backend**: Flask API with scikit-learn models
- **Models**: Random Forest classifiers with optimized hyperparameters

## Prerequisites
- Python 3.8+
- Node.js 14+
- npm/yarn

## Installation

### 1. Clone the repository
```bash
git clone <YOUR_REPOSITORY_URL>
cd health-symptom-prediction
```

### 2. Install Python dependencies and train models
```bash
# Install Python dependencies
pip install -r requirements.txt

# Train the models (this generates the model files)
python train_model.py
```

### 3. Start the backend server
```bash
python app.py
```

### 4. In a new terminal, set up and start the frontend
```bash
# Navigate to frontend directory
cd health_ui

# Install dependencies
npm install

# Start development server
npm start
```

## Model Regeneration
The model files (in the `model/` directory) and the dataset (`health_symptom.csv`) are not included in the repository due to their size. To regenerate them:

1. Run the training script: `python train_model.py`
2. This will create the necessary model files in the `model/` directory

## API Endpoints
- `GET /` - Health check
- `POST /api/predict` - Prediction endpoint

### Prediction Request Format
```json
{
  "age": 30,
  "fever": 0,
  "cough": 0,
  "fatigue": 0,
  "headache": 0,
  "stomach_pain": 0,
  "sleep_hours": 8,
  "stress_level": 0
}
```

### Prediction Response Format
```json
{
  "predicted_disease": "General Fatigue",
  "predicted_risk": "Low",
  "confidence": 98.45,
  "details": {...},
  "probabilities": {...}
}
```

## Project Structure
```
Health_symptoms_prediction/
├── app.py                 # Main Flask application
├── app_production.py      # Production-ready Flask API
├── train_model.py         # Model training script
├── health_ui/             # React frontend
│   ├── src/
│   └── public/
├── requirements.txt       # Python dependencies
├── requirements_prod.txt  # Production dependencies
├── model_performance_report.txt  # Detailed performance report
├── Procfile               # Deployment configuration for Heroku
└── README.md
```

## Deployment

### Backend Deployment Options
- **Heroku**: The project includes a Procfile for easy Heroku deployment
- **Other platforms**: Use the production app (`app_production.py`) with Gunicorn

### Frontend Deployment Options
- **Vercel**: Can deploy the `health_ui` directory directly
- **Netlify**: Can deploy the `health_ui` directory directly
- **GitHub Pages**: Build the React app and deploy the build folder

Note: When deploying, you'll need to train the models first by running `python train_model.py` on the deployment platform.

## Contributing
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License
This project is licensed under the MIT License.
