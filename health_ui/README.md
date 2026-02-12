# Health Symptom Analyzer UI

A React-based user interface for the health symptom prediction project.

## Features

- Modern, responsive UI built with React
- Dynamic form for entering health symptoms
- Real-time prediction results
- Risk level visualization with color coding
- Mobile-friendly design

## Prerequisites

- Node.js (v14 or higher)
- The Flask backend service running on `http://localhost:5000`

## Installation

1. Navigate to the health_ui directory:
   ```bash
   cd health_ui
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Start the development server:
   ```bash
   npm start
   ```

## Usage

1. Make sure the Flask backend is running (run `python app.py` in the parent directory)
2. Start the React app with `npm start`
3. Open your browser to `http://localhost:3000`
4. Enter your symptoms in the form
5. Click "Analyze Symptoms" to get predictions

## API Integration

The UI communicates with the Flask backend at `http://localhost:5000/api/predict` endpoint.

## Project Structure

- `src/App.js` - Main application component
- `src/App.css` - Styling for the application
- `public/index.html` - HTML template