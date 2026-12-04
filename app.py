
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🩺",
    layout="wide"
)

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    diabetes_model = joblib.load("models/medipredict_model.pkl")
    heart_model = joblib.load("models/heart_disease_model.pkl")
    kidney_model = joblib.load("models/kidney_disease_model.pkl")

    diabetes_features = joblib.load("models/feature_names.pkl")
    heart_features = joblib.load("models/heart_feature_names.pkl")
    kidney_features = joblib.load("models/kidney_feature_names.pkl")

    heart_defaults = joblib.load("models/heart_defaults.pkl")
    kidney_defaults = joblib.load("models/kidney_defaults.pkl")

    return (
        diabetes_model, heart_model, kidney_model,
        diabetes_features, heart_features, kidney_features,
        heart_defaults, kidney_defaults
    )

(
    diabetes_model, heart_model, kidney_model,
    diabetes_features, heart_features, kidney_features,
    heart_defaults, kidney_defaults
) = load_models()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071526, #0B2035);
    color: #EAF4FF;
}
[data-testid="stSidebar"] {
    background: #0B1C2D;
}
h1, h2, h3 {
    color: #42D9E8 !important;
}
p, label, .stMarkdown {
    color: #D8E8F5;
}
div[data-testid="stMetric"] {
    background: #102B42;
    border: 1px solid #1B5068;
    padding: 18px;
    border-radius: 14px;
}
.stButton > button {
    background: #11B8C9;
    color: #061624;
    border-radius: 9px;
    border: none;
    font-weight: bold;
    padding: 10px 22px;
}
.stButton > button:hover {
    background: #42D9E8;
    color: #061624;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🩺 MediPredict AI")
st.sidebar.caption("Early Disease Risk Prediction")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Diabetes Prediction",
        "Heart Disease Prediction",
        "Kidney Disease Prediction",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Machine Learning Based Educational Project")

# ---------------- COMMON RESULT ----------------

def show_prediction(model, input_data, disease_name):
    probability = float(model.predict_proba(input_data)[0][1])
    prediction = int(model.predict(input_data)[0])

    # Illustrative project display bands only
    if probability < 0.30:
        risk_level = "LOW"
        risk_color = "#22C55E"
        risk_message = "Lower model-estimated probability"
    elif probability < 0.60:
        risk_level = "MODERATE"
        risk_color = "#F59E0B"
        risk_message = "Intermediate model-estimated probability"
    else:
        risk_level = "HIGH"
        risk_color = "#EF4444"
        risk_message = "Higher model-estimated probability"

    st.divider()
    st.subheader("AI Risk Assessment")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Model Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.markdown(
            f"""
            <div style="
                background:#102B42;
                border:1px solid {risk_color};
                border-radius:14px;
                padding:16px;
                text-align:center;
            ">
                <div style="color:#D8E8F5;">RISK CATEGORY</div>
                <h2 style="color:{risk_color} !important;">
                    {risk_level}
                </h2>
                <div style="color:#D8E8F5;">{risk_message}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.progress(probability)

    if prediction == 1:
        st.warning(f"Model prediction: Positive for {disease_name}")
    else:
        st.success(f"Model prediction: Negative for {disease_name}")

    st.caption(
        "Risk categories are illustrative software display bands, "
        "not clinically validated thresholds. Model probability is "
        "not an individual's medically established disease risk."
    )

    st.warning(
        "Educational prototype only. This result is not a medical "
        "diagnosis or a substitute for professional medical advice."
    )


# ---------------- OVERVIEW ----------------
if page == "Overview":

    st.title("🩺 MediPredict AI")
    st.subheader("Early Disease Risk Prediction System")

    st.write(
        "An educational machine-learning application that explores "
        "three disease prediction tasks using separate trained models."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Prediction Modules", "03")
        st.write("🩸 Diabetes")

    with col2:
        st.metric("Prediction Modules", "03")
        st.write("❤️ Heart Disease")

    with col3:
        st.metric("Prediction Modules", "03")
        st.write("🧪 Kidney Disease")

    st.divider()
    st.subheader("Project Workflow")

    st.markdown("""
    **01 — Data Collection**

    Datasets are collected for diabetes, heart disease and kidney disease.

    **02 — Data Preprocessing**

    Missing values, categorical features and numerical features are handled.

    **03 — Model Training**

    Machine-learning classification models are trained and evaluated.

    **04 — Prediction**

    Users enter input values and receive a model-generated prediction.
    """)

    st.info("Choose a prediction module from the sidebar to get started.")

# ---------------- DIABETES ----------------
elif page == "Diabetes Prediction":

    st.title("🩸 Diabetes Prediction")
    st.write("Enter the required health-related input values.")

    with st.form("diabetes_form"):

        col1, col2 = st.columns(2)

        with col1:
            pregnancies = st.number_input("Pregnancies", 0, 20, 1)
            glucose = st.number_input("Glucose", 0.0, 300.0, 120.0)
            bp = st.number_input("Blood Pressure", 0.0, 200.0, 70.0)
            skin = st.number_input("Skin Thickness", 0.0, 100.0, 20.0)

        with col2:
            insulin = st.number_input("Insulin", 0.0, 1000.0, 80.0)
            bmi = st.number_input("BMI", 0.0, 100.0, 25.0)
            dpf = st.number_input(
                "Diabetes Pedigree Function", 0.0, 3.0, 0.5
            )
            age = st.number_input("Age", 1, 120, 30)

        submitted = st.form_submit_button("Predict Diabetes")

    if submitted:
        values = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": bp,
            "SkinThickness": skin,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age
        }

        input_data = pd.DataFrame(
            [[values[col] for col in diabetes_features]],
            columns=diabetes_features
        )

        show_prediction(
            diabetes_model, input_data, "Diabetes"
        )

# ---------------- HEART ----------------
elif page == "Heart Disease Prediction":

    st.title("❤️ Heart Disease Prediction")
    st.write("Enter the 13 features required by the trained model.")

    with st.form("heart_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", 1, 120, 50)
            sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
            cp = st.selectbox("Chest Pain Type (cp)", [1, 2, 3, 4])
            trestbps = st.number_input(
                "Resting Blood Pressure", 50.0, 250.0,
                float(heart_defaults.get("trestbps", 130))
            )
            chol = st.number_input(
                "Cholesterol", 50.0, 700.0,
                float(heart_defaults.get("chol", 240))
            )
            fbs = st.selectbox("Fasting Blood Sugar (fbs)", [0, 1])
            restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])

        with col2:
            thalach = st.number_input(
                "Maximum Heart Rate (thalach)", 50.0, 250.0,
                float(heart_defaults.get("thalach", 150))
            )
            exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])
            oldpeak = st.number_input(
                "Oldpeak", 0.0, 10.0,
                float(heart_defaults.get("oldpeak", 1.0))
            )
            slope = st.selectbox("Slope", [1, 2, 3])
            ca = st.selectbox("Number of Major Vessels (ca)", [0.0, 1.0, 2.0, 3.0])
            thal = st.selectbox("Thal", [3.0, 6.0, 7.0])

        submitted = st.form_submit_button("Predict Heart Disease")

    if submitted:
        values = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }

        input_data = pd.DataFrame(
            [[values[col] for col in heart_features]],
            columns=heart_features
        )

        show_prediction(
            heart_model, input_data, "Heart Disease"
        )

# ---------------- KIDNEY ----------------
elif page == "Kidney Disease Prediction":

    st.title("🧪 Kidney Disease Prediction")
    st.write("Enter the required numerical and categorical features.")

    with st.form("kidney_form"):

        st.subheader("Numerical Features")

        kidney_numeric = [
            "age", "bp", "sg", "al", "su", "bgr", "bu",
            "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"
        ]

        numeric_values = {}

        col1, col2 = st.columns(2)

        for i, feature in enumerate(kidney_numeric):
            default = float(kidney_defaults.get(feature, 0.0))

            with (col1 if i % 2 == 0 else col2):
                numeric_values[feature] = st.number_input(
                    feature.upper(),
                    value=default,
                    key=f"kidney_{feature}"
                )

        st.divider()
        st.subheader("Categorical Features")

        kidney_categories = {
            "rbc": ["normal", "abnormal"],
            "pc": ["normal", "abnormal"],
            "pcc": ["notpresent", "present"],
            "ba": ["notpresent", "present"],
            "htn": ["no", "yes"],
            "dm": ["no", "yes"],
            "cad": ["no", "yes"],
            "appet": ["good", "poor"],
            "pe": ["no", "yes"],
            "ane": ["no", "yes"]
        }

        categorical_values = {}
        col1, col2 = st.columns(2)

        for i, (feature, options) in enumerate(kidney_categories.items()):
            default = kidney_defaults.get(feature, options[0])
            default_index = options.index(default) if default in options else 0

            with (col1 if i % 2 == 0 else col2):
                categorical_values[feature] = st.selectbox(
                    feature.upper(),
                    options,
                    index=default_index,
                    key=f"kidney_{feature}"
                )

        submitted = st.form_submit_button("Predict Kidney Disease")

    if submitted:
        values = {**numeric_values, **categorical_values}

        input_data = pd.DataFrame(
            [[values[col] for col in kidney_features]],
            columns=kidney_features
        )

        show_prediction(
            kidney_model, input_data, "Kidney Disease"
        )

# ---------------- ABOUT ----------------
elif page == "About Project":

    st.title("About MediPredict AI")

    st.subheader("Project Objective")
    st.write(
        "To develop an educational machine-learning application "
        "that demonstrates prediction workflows for diabetes, "
        "heart disease and chronic kidney disease."
    )

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Streamlit
    - Joblib
    """)

    st.subheader("Machine Learning")
    st.markdown("""
    Separate trained classification models are used for each disease.
    Input preprocessing is performed according to each model's pipeline.
    """)

    st.subheader("Disclaimer")
    st.warning(
        "MediPredict AI is an academic prototype. Its predictions "
        "are not clinically validated and must not be treated as "
        "medical diagnoses or treatment recommendations."
    )

st.sidebar.divider()
st.sidebar.caption("MediPredict AI | Academic Project")
