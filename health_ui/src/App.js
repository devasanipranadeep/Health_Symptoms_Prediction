import React, { useState } from 'react';
import './App.css';

function App() {
  const [formData, setFormData] = useState({
    age: 30,
    fever: 0,
    cough: 0,
    fatigue: 0,
    headache: 0,
    stomach_pain: 0,
    sleep_hours: 8,
    stress_level: 0
  });

  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: parseFloat(value)
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    
    try {
      const apiUrl = process.env.REACT_APP_API_URL || 'http://localhost:5000';
      const response = await fetch(`${apiUrl}/api/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(formData)
      });

      if (!response.ok) {
        const errorText = await response.text();
        console.error('API Error Response:', errorText);
        throw new Error(`Failed to get prediction: ${response.status} - ${errorText}`);
      }

      const data = await response.json();
      console.log('API Response:', data); // Debug log
      setPrediction(data);
    } catch (err) {
      console.error('API Error:', err);
      if (err.message.includes('Failed to fetch')) {
        setError('Unable to connect to the server. Please make sure the backend is running and accessible.');
      } else {
        setError(err.message);
      }
    } finally {
      setLoading(false);
    }
  };

  const resetForm = () => {
    setFormData({
      age: 30,
      fever: 0,
      cough: 0,
      fatigue: 0,
      headache: 0,
      stomach_pain: 0,
      sleep_hours: 8,
      stress_level: 0
    });
    setPrediction(null);
    setError(null);
  };

  return (
    <div className="App">
      <div className="container">
        <header className="header">
          <h1>Health Symptom Analyzer</h1>
          <p>Enter your symptoms to get health predictions</p>
        </header>

        <div className="floating-elements">
          <div className="floating-element element-1"></div>
          <div className="floating-element element-2"></div>
          <div className="floating-element element-3"></div>
        </div>

        <div className="content">
          <form onSubmit={handleSubmit} className="prediction-form">
            <div className="form-grid">
              <div className="form-group">
                <label htmlFor="age">Age:</label>
                <input
                  type="number"
                  id="age"
                  name="age"
                  min="0"
                  max="120"
                  value={formData.age}
                  onChange={handleChange}
                  required
                />
              </div>

              <div className="form-group">
                <label htmlFor="sleep_hours">Sleep Hours:</label>
                <input
                  type="number"
                  id="sleep_hours"
                  name="sleep_hours"
                  min="0"
                  max="24"
                  step="0.5"
                  value={formData.sleep_hours}
                  onChange={handleChange}
                  required
                />
              </div>

              <div className="form-group">
                <label htmlFor="fever">Fever Level:</label>
                <select
                  id="fever"
                  name="fever"
                  value={formData.fever}
                  onChange={handleChange}
                  required
                >
                  <option value={0}>No Fever (0)</option>
                  <option value={1}>Mild (1)</option>
                  <option value={2}>Moderate (2)</option>
                  <option value={3}>High (3)</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="cough">Cough Level:</label>
                <select
                  id="cough"
                  name="cough"
                  value={formData.cough}
                  onChange={handleChange}
                  required
                >
                  <option value={0}>None (0)</option>
                  <option value={1}>Mild (1)</option>
                  <option value={2}>Moderate (2)</option>
                  <option value={3}>Severe (3)</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="fatigue">Fatigue Level:</label>
                <select
                  id="fatigue"
                  name="fatigue"
                  value={formData.fatigue}
                  onChange={handleChange}
                  required
                >
                  <option value={0}>None (0)</option>
                  <option value={1}>Mild (1)</option>
                  <option value={2}>Moderate (2)</option>
                  <option value={3}>Severe (3)</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="headache">Headache Level:</label>
                <select
                  id="headache"
                  name="headache"
                  value={formData.headache}
                  onChange={handleChange}
                  required
                >
                  <option value={0}>None (0)</option>
                  <option value={1}>Mild (1)</option>
                  <option value={2}>Moderate (2)</option>
                  <option value={3}>Severe (3)</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="stomach_pain">Stomach Pain Level:</label>
                <select
                  id="stomach_pain"
                  name="stomach_pain"
                  value={formData.stomach_pain}
                  onChange={handleChange}
                  required
                >
                  <option value={0}>None (0)</option>
                  <option value={1}>Mild (1)</option>
                  <option value={2}>Moderate (2)</option>
                  <option value={3}>Severe (3)</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="stress_level">Stress Level:</label>
                <select
                  id="stress_level"
                  name="stress_level"
                  value={formData.stress_level}
                  onChange={handleChange}
                  required
                >
                  <option value={0}>Low (0)</option>
                  <option value={1}>Medium (1)</option>
                  <option value={2}>High (2)</option>
                  <option value={3}>Very High (3)</option>
                </select>
              </div>
            </div>

                    <div className="form-actions">
              <button type="submit" disabled={loading} className="btn-submit">
                {loading ? (
                  <>
                    <span className="loading-spinner"></span>
                    Analyzing...
                  </>
                ) : 'Analyze Symptoms'}
              </button>
              <button type="button" onClick={resetForm} className="btn-reset">
                Reset Form
              </button>
            </div>
          </form>

          {error && (
            <div className="error-message">
              <h3>Error</h3>
              <p>{error}</p>
            </div>
          )}

          {prediction && !loading && (
            <div className={`prediction-results ${prediction.predicted_risk}`}>
              <h2>Prediction Results</h2>
              
              <div className="result-item">
                <span className="result-label">Predicted Disease:</span>
                <span className="result-value">{prediction.predicted_disease}</span>
              </div>
              
              <div className="result-item">
                <span className="result-label">Risk Level:</span>
                <span className="result-value">{prediction.predicted_risk}</span>
              </div>
              
              <div className="result-item">
                <span className="result-label">Confidence:</span>
                <span className="result-value">{prediction.confidence}%</span>
              </div>
              
              <div className="symptoms-summary">
                <h3>Your Symptoms:</h3>
                <ul>
                  <li>Age: {prediction.details.age}</li>
                  <li>Fever: {['None', 'Mild', 'Moderate', 'High'][prediction.details.fever_level]}</li>
                  <li>Cough: {['None', 'Mild', 'Moderate', 'Severe'][prediction.details.cough_level]}</li>
                  <li>Fatigue: {['None', 'Mild', 'Moderate', 'Severe'][prediction.details.fatigue_level]}</li>
                  <li>Headache: {['None', 'Mild', 'Moderate', 'Severe'][prediction.details.headache_level]}</li>
                  <li>Stomach Pain: {['None', 'Mild', 'Moderate', 'Severe'][prediction.details.stomach_pain_level]}</li>
                  <li>Sleep: {prediction.details.sleep_hours} hours</li>
                  <li>Stress: {['Low', 'Medium', 'High', 'Very High'][prediction.details.stress_level]}</li>
                </ul>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;