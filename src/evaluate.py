import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    confusion_matrix, 
    roc_curve, 
    auc
)

# ----------------------------
# PATH SETUP
# ----------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "model", "diabetes_model.pkl")
scaler_path = os.path.join(BASE_DIR, "model", "scaler.pkl")
data_path = os.path.join(BASE_DIR, "data", "diabetes.csv")

# ----------------------------
# LOAD DATA & MODEL
# ----------------------------

print("--- Loading Model & Data ---")

if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    print("Error: Model or Scaler not found. Please run src/train_model.py first.")
    exit()

model = pickle.load(open(model_path, "rb"))
scaler = pickle.load(open(scaler_path, "rb"))
df = pd.read_csv(data_path)

# ----------------------------
# PREPROCESSING
# ----------------------------

# Replace zero values (same as training)
columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in columns:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].median(), inplace=True)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Scale data
X_scaled = scaler.transform(X)

# ----------------------------
# EVALUATION
# ----------------------------

y_pred = model.predict(X_scaled)
y_probs = model.predict_proba(X_scaled)[:, 1]

accuracy = accuracy_score(y, y_pred)
print(f"\nOverall Model Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y, y_pred))

# ----------------------------
# VISUALIZATION
# ----------------------------

print("\n--- Displaying Performance Graphs ---")

# 1. Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Diabetes', 'Diabetes'], yticklabels=['No Diabetes', 'Diabetes'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show() # This will open a window on your computer

# 2. ROC Curve
fpr, tpr, thresholds = roc_curve(y, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.show() # This will open a window on your computer

print("\n--- Evaluation Complete ---")
