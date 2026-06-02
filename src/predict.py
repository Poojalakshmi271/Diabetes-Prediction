import pickle
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR,"model","diabetes_model.pkl")
scaler_path = os.path.join(BASE_DIR,"model","scaler.pkl")

model = pickle.load(open(model_path,"rb"))
scaler = pickle.load(open(scaler_path,"rb"))

def predict_diabetes(data):

    data = np.array(data).reshape(1,-1)
    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        return "High Risk of Diabetes"
    else:
        return "Low Risk of Diabetes"