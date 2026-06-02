import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Path setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR, "data", "diabetes.csv")

# Load dataset
df = pd.read_csv(data_path)

print("Dataset Loaded Successfully")
print("Shape:", df.shape)

# -------------------------------
# 1 Dataset Information
# -------------------------------

print("\nDataset Info")
print(df.info())

# -------------------------------
# 2 Statistical Summary
# -------------------------------

print("\nStatistical Summary")
print(df.describe())

# -------------------------------
# 3 Check Missing Values
# -------------------------------

print("\nMissing Values")
print(df.isnull().sum())

# -------------------------------
# 4 Outcome Distribution
# -------------------------------

plt.figure()
sns.countplot(x="Outcome", data=df)
plt.title("Diabetes Outcome Distribution")
plt.show()

# -------------------------------
# 5 Correlation Heatmap
# -------------------------------

plt.figure()
sns.heatmap(df.corr(), annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()

# -------------------------------
# 6 Glucose Distribution
# -------------------------------

plt.figure()
sns.histplot(df["Glucose"], kde=True)
plt.title("Glucose Distribution")
plt.show()

# -------------------------------
# 7 BMI Distribution
# -------------------------------

plt.figure()
sns.histplot(df["BMI"], kde=True)
plt.title("BMI Distribution")
plt.show()

# -------------------------------
# 8 Age vs Outcome
# -------------------------------

plt.figure()
sns.boxplot(x="Outcome", y="Age", data=df)
plt.title("Age vs Diabetes")
plt.show()

# -------------------------------
# 9 Glucose vs Outcome
# -------------------------------

plt.figure()
sns.boxplot(x="Outcome", y="Glucose", data=df)
plt.title("Glucose vs Diabetes")
plt.show()

print("\nEDA Completed Successfully")