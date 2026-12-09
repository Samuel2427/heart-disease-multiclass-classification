# Heart Disease Multiclass Classification App
import pandas as pd
import joblib
import gradio as gr

# Load the saved model
model = joblib.load('multiclass_heart_disease_model.pkl')

def predict_heart_disease(age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal):
    patient_data = pd.DataFrame([{ 'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal }])
    prediction = model.predict(patient_data)[0]
    probabilities = model.predict_proba(patient_data)[0]
    result = f'Predicted Target Class: {prediction}'
    probability_results = {f'Class {c}': float(p) for c, p in zip(model.classes_, probabilities)}
    return result, probability_results
