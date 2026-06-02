import pandas as pd
import numpy as np
import os
import pickle

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR,"data","diabetes.csv")

df = pd.read_csv(data_path)

# Replace invalid zeros
columns = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]

for col in columns:
    df[col] = df[col].replace(0,np.nan)
    df[col].fillna(df[col].median(), inplace=True)

# Feature Engineering
df["BMI_Age"] = df["BMI"] * df["Age"]
df["Glucose_BMI"] = df["Glucose"] / df["BMI"]

X = df.drop("Outcome",axis=1)
y = df["Outcome"]

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test,y_pred)

print("\nAccuracy:",accuracy)
print("\nClassification Report\n")
print(classification_report(y_test,y_pred))

scores = cross_val_score(model,X,y,cv=5)

print("\nCross Validation Accuracy:",scores.mean())

model_dir = os.path.join(BASE_DIR,"model")
os.makedirs(model_dir,exist_ok=True)

pickle.dump(model,open(os.path.join(model_dir,"diabetes_model.pkl"),"wb"))
pickle.dump(scaler,open(os.path.join(model_dir,"scaler.pkl"),"wb"))

print("\nModel Saved Successfully")