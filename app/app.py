import streamlit as st
import sys
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

# ----------------------------
# PATH SETUP
# ----------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

model_path = os.path.join(BASE_DIR,"model","diabetes_model.pkl")
scaler_path = os.path.join(BASE_DIR,"model","scaler.pkl")
data_path = os.path.join(BASE_DIR,"data","diabetes.csv")

model = pickle.load(open(model_path,"rb"))
scaler = pickle.load(open(scaler_path,"rb"))

df = pd.read_csv(data_path)

# ----------------------------
# PAGE CONFIG
# ----------------------------

st.set_page_config(page_title="AI Diabetes Prediction System", layout="wide")

# ----------------------------
# CUSTOM UI STYLE
# ----------------------------

st.markdown("""
<style>

.title{
font-size:40px;
font-weight:bold;
text-align:center;
color:white;
background:linear-gradient(90deg,#2ecc71,#27ae60);
padding:20px;
border-radius:10px;
}

.result-high{
background-color:#ff4b4b;
color:white;
padding:15px;
font-size:25px;
border-radius:10px;
text-align:center;
}

.result-low{
background-color:#2ecc71;
color:white;
padding:15px;
font-size:25px;
border-radius:10px;
text-align:center;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------
# TITLE
# ----------------------------

st.markdown('<div class="title">AI Diabetes Prediction & Recommendation System</div>', unsafe_allow_html=True)

st.write("Enter patient health information to predict diabetes risk.")

# ----------------------------
# SIDEBAR INPUTS
# ----------------------------

st.sidebar.header("Patient Health Data")

preg = st.sidebar.slider("Pregnancies",0,15,1)
glucose = st.sidebar.slider("Glucose",50,200,120)
bp = st.sidebar.slider("Blood Pressure",40,120,70)
skin = st.sidebar.slider("Skin Thickness",10,60,20)
insulin = st.sidebar.slider("Insulin",15,300,80)
bmi = st.sidebar.slider("BMI",15.0,50.0,25.0)
dpf = st.sidebar.slider("Diabetes Pedigree Function",0.0,2.5,0.5)
age = st.sidebar.slider("Age",18,80,30)

# ----------------------------
# PREDICTION
# ----------------------------

if st.button("Predict Diabetes Risk"):

    data = np.array([[preg,glucose,bp,skin,insulin,bmi,dpf,age]])
    data = scaler.transform(data)

    prediction = model.predict(data)
    probability = model.predict_proba(data)

    risk = probability[0][1] * 100
    health_score = 100 - risk

    if prediction[0] == 1:

        st.markdown(
        '<div class="result-high">High Risk of Diabetes</div>',
        unsafe_allow_html=True)

        result = "High Risk of Diabetes"

    else:

        st.markdown(
        '<div class="result-low">Low Risk of Diabetes</div>',
        unsafe_allow_html=True)

        result = "Low Risk of Diabetes"

    st.subheader(f"Diabetes Risk Probability: {risk:.2f}%")

    st.progress(int(risk))

# ----------------------------
# RISK GAUGE METER
# ----------------------------

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk,
        title={'text': "Diabetes Risk Level"},
        gauge={
            'axis': {'range': [0,100]},
            'bar': {'color': "red"},
            'steps': [
                {'range':[0,30],'color':'green'},
                {'range':[30,70],'color':'yellow'},
                {'range':[70,100],'color':'red'}
            ]
        }
    ))

    st.plotly_chart(fig)

# ----------------------------
# HEALTH SCORE
# ----------------------------

    st.subheader(f"Health Score: {health_score:.0f} / 100")

# ----------------------------
# RECOMMENDATIONS
# ----------------------------

    st.subheader("Lifestyle Recommendations")

    recommendations = []

    if glucose > 125:
        recommendations.append("Reduce sugar intake")

    if bmi > 30:
        recommendations.append("Follow a healthy weight loss plan")

    if age > 40:
        recommendations.append("Regular health checkups recommended")

    recommendations.append("Exercise at least 30 minutes daily")
    recommendations.append("Eat more vegetables and fruits")

    for r in recommendations:
        st.write("•", r)

# ----------------------------
# DOWNLOAD REPORT
# ----------------------------

    report = f"""
Patient Health Report

Pregnancies: {preg}
Glucose: {glucose}
Blood Pressure: {bp}
Skin Thickness: {skin}
Insulin: {insulin}
BMI: {bmi}
Diabetes Pedigree Function: {dpf}
Age: {age}

Prediction: {result}

Risk Probability: {risk:.2f}%

Health Score: {health_score:.0f}/100
"""

    st.download_button(
        label="Download Health Report",
        data=report,
        file_name="diabetes_health_report.txt"
    )

# ----------------------------
# FEATURE IMPORTANCE
# ----------------------------

st.subheader("Feature Importance")

features = [
"Pregnancies",
"Glucose",
"BloodPressure",
"SkinThickness",
"Insulin",
"BMI",
"DiabetesPedigreeFunction",
"Age"
]

importances = model.feature_importances_

fig, ax = plt.subplots()

ax.barh(features, importances)

ax.set_title("Feature Importance in Prediction")

st.pyplot(fig)

# ----------------------------
# HEALTH DASHBOARD
# ----------------------------

st.subheader("Health Data Analytics")

col1, col2 = st.columns(2)

with col1:

    fig1, ax1 = plt.subplots()

    sns.histplot(df["Glucose"], kde=True, ax=ax1)

    ax1.set_title("Glucose Distribution")

    st.pyplot(fig1)

with col2:

    fig2, ax2 = plt.subplots()

    sns.histplot(df["BMI"], kde=True, ax=ax2)

    ax2.set_title("BMI Distribution")

    st.pyplot(fig2)

col3, col4 = st.columns(2)

with col3:

    fig3, ax3 = plt.subplots()

    sns.boxplot(x="Outcome", y="Age", data=df, ax=ax3)

    ax3.set_title("Age vs Diabetes")

    st.pyplot(fig3)

with col4:

    fig4, ax4 = plt.subplots()

    sns.countplot(x="Outcome", data=df, ax=ax4)

    ax4.set_title("Diabetes Outcome Distribution")

    st.pyplot(fig4)