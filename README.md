# MediPredict AI

## 🚀 Live Application
[Open MediPredict AI](https://medicalprediction-ai.streamlit.app/)

## 💻 GitHub Repository
[View Source Code](https://github.com/bhanuraghav6792-hash/MediPredict-AI)



# MediPredict AI

## Early Disease Risk Prediction System

MediPredict AI is an educational machine learning project.
It estimates risk for three diseases:
- Diabetes
- Heart Disease
- Chronic Kidney Disease

## Features
- Three separate prediction modules
- Interactive Streamlit interface
- Model-estimated probability
- Illustrative LOW, MODERATE and HIGH categories

## Technologies
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

## Project Structure
```text
MediPredict-AI/
|-- app.py
|-- requirements.txt
|-- README.md
|-- models/
    |-- medipredict_model.pkl
    |-- feature_names.pkl
    |-- heart_disease_model.pkl
    |-- heart_feature_names.pkl
    |-- kidney_disease_model.pkl
    |-- kidney_feature_names.pkl
    |-- heart_defaults.pkl
    |-- kidney_defaults.pkl
```

## Run Locally
1. Clone the GitHub repository.
2. Install dependencies: pip install -r requirements.txt
3. Run: streamlit run app.py

## Deployment
Designed for deployment using Streamlit Community Cloud.

## Disclaimer
This is an educational prototype, not a medical diagnosis tool.
Predictions are not clinically validated.
Risk categories are illustrative, not medical thresholds.
Consult a qualified healthcare professional for medical advice.

## Project Information
- Project: MediPredict AI
- Domain: Machine Learning / Healthcare
- Purpose: Academic Project
