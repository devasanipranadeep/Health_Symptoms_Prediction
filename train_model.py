import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

def load_and_preprocess_data(file_path):
    """
    Load the health symptom data and preprocess it for modeling
    """
    # Load the data
    df = pd.read_csv(file_path)
    print(f"Loaded dataset with {len(df)} records")
    
    # Use original data without noise for higher confidence predictions
    import numpy as np
    
    # Features for disease prediction
    disease_features = ['age', 'fever', 'cough', 'fatigue', 'headache', 'stomach_pain', 'sleep_hours', 'stress_level']
    X_disease = df[disease_features].copy()
    
    # Features for risk prediction
    risk_features = ['age', 'fever', 'cough', 'fatigue', 'headache', 'stomach_pain', 'sleep_hours', 'stress_level']
    X_risk = df[risk_features].copy()
    
    # No noise added for higher confidence in predictions
    
    # Target variables
    y_disease = df['disease']
    y_risk = df['risk']
    
    return X_disease, X_risk, y_disease, y_risk, disease_features, risk_features

def train_disease_model(X, y):
    """
    Train a model to predict diseases based on symptoms
    """
    print("Training Disease Prediction Model...")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train the model with parameters for higher confidence
    disease_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=15, 
        min_samples_split=5, 
        min_samples_leaf=2, 
        max_features='sqrt',
        random_state=42, 
        n_jobs=-1,
        bootstrap=True,
        oob_score=True
    )
    disease_model.fit(X_train, y_train)
    
    # Evaluate the model on the entire test set
    y_pred = disease_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Disease Model Performance Metrics:")
    print(f"  Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Total Test Samples: {len(y_test)}")
    print(f"  Correct Predictions: {int(accuracy * len(y_test))}")
    print(f"  Incorrect Predictions: {len(y_test) - int(accuracy * len(y_test))}")
    
    # Calculate per-class metrics
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred, average=None)
    
    print(f"\nPer-Class Performance:")
    unique_labels = sorted(set(y))
    for i, label in enumerate(unique_labels):
        prec = precision[i] * 100
        rec = recall[i] * 100
        f1_scr = f1[i] * 100
        supp = support[i]
        print(f"  {label}: Precision: {prec:.2f}%, Recall: {rec:.2f}%, F1-Score: {f1_scr:.2f}%, Support: {supp}")
    
    # Calculate macro and weighted averages
    macro_precision = np.mean(precision) * 100
    macro_recall = np.mean(recall) * 100
    macro_f1 = np.mean(f1) * 100
    weighted_precision = np.average(precision, weights=support) * 100
    weighted_recall = np.average(recall, weights=support) * 100
    weighted_f1 = np.average(f1, weights=support) * 100
    
    print(f"\nOverall Averages:")
    print(f"  Macro Average - Precision: {macro_precision:.2f}%, Recall: {macro_recall:.2f}%, F1-Score: {macro_f1:.2f}%")
    print(f"  Weighted Average - Precision: {weighted_precision:.2f}%, Recall: {weighted_recall:.2f}%, F1-Score: {weighted_f1:.2f}%")
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))
    
    return disease_model

def train_risk_model(X, y):
    """
    Train a model to predict risk levels based on symptoms
    """
    print("\nTraining Risk Assessment Model...")
    
    # Encode the risk labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    # Create and train the model with parameters for higher confidence
    risk_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=15, 
        min_samples_split=5, 
        min_samples_leaf=2, 
        max_features='sqrt',
        random_state=42, 
        n_jobs=-1,
        bootstrap=True,
        oob_score=True
    )
    risk_model.fit(X_train, y_train)
    
    # Evaluate the model on the entire test set
    y_pred = risk_model.predict(X_test)
    y_test_decoded = le.inverse_transform(y_test)
    y_pred_decoded = le.inverse_transform(y_pred)
    accuracy = accuracy_score(y_test_decoded, y_pred_decoded)
    
    print(f"Risk Model Performance Metrics:")
    print(f"  Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Total Test Samples: {len(y_test_decoded)}")
    print(f"  Correct Predictions: {int(accuracy * len(y_test_decoded))}")
    print(f"  Incorrect Predictions: {len(y_test_decoded) - int(accuracy * len(y_test_decoded))}")
    
    # Calculate per-class metrics
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(y_test_decoded, y_pred_decoded, average=None)
    
    print(f"\nPer-Class Performance:")
    unique_labels = sorted(set(y))
    for i, label in enumerate(le.classes_):
        prec = precision[i] * 100
        rec = recall[i] * 100
        f1_scr = f1[i] * 100
        supp = support[i]
        print(f"  {label}: Precision: {prec:.2f}%, Recall: {rec:.2f}%, F1-Score: {f1_scr:.2f}%, Support: {supp}")
    
    # Calculate macro and weighted averages
    macro_precision = np.mean(precision) * 100
    macro_recall = np.mean(recall) * 100
    macro_f1 = np.mean(f1) * 100
    weighted_precision = np.average(precision, weights=support) * 100
    weighted_recall = np.average(recall, weights=support) * 100
    weighted_f1 = np.average(f1, weights=support) * 100
    
    print(f"\nOverall Averages:")
    print(f"  Macro Average - Precision: {macro_precision:.2f}%, Recall: {macro_recall:.2f}%, F1-Score: {macro_f1:.2f}%")
    print(f"  Weighted Average - Precision: {weighted_precision:.2f}%, Recall: {weighted_recall:.2f}%, F1-Score: {weighted_f1:.2f}%")
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test_decoded, y_pred_decoded))
    
    return risk_model, le

def save_models(disease_model, risk_model, risk_encoder):
    """
    Save the trained models to disk
    """
    print("\nSaving models...")
    joblib.dump(disease_model, 'model/disease_model.pkl')
    joblib.dump(risk_model, 'model/risk_model.pkl')
    joblib.dump(risk_encoder, 'model/encoders.pkl')
    print("Models saved successfully!")

def main():
    # Load and preprocess data
    X_disease, X_risk, y_disease, y_risk, disease_features, risk_features = load_and_preprocess_data('health_symptom.csv')
    
    # Train disease prediction model
    disease_model = train_disease_model(X_disease, y_disease)
    
    # Train risk assessment model
    risk_model, risk_encoder = train_risk_model(X_risk, y_risk)
    
    # Save models
    save_models(disease_model, risk_model, risk_encoder)
    
    print("\nModel training completed successfully!")

if __name__ == "__main__":
    main()