"""
diabetes_build.py — trains and saves model on server
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
print("Training diabetes prediction model...")

url  = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
        'Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
df = pd.read_csv(url, names=cols)

# Fix impossible zeros
for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
    df[col] = df[col].replace(0, df[df[col] != 0][col].median())

X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X_train_scaled, y_train)
acc = accuracy_score(y_test, model.predict(X_test_scaled))
print(f"Model trained! Accuracy = {acc:.4f}")

with open(os.path.join(BASE_DIR, 'diabetes_model.pkl'),  'wb') as f: pickle.dump(model,  f)
with open(os.path.join(BASE_DIR, 'diabetes_scaler.pkl'), 'wb') as f: pickle.dump(scaler, f)
print("Saved: diabetes_model.pkl, diabetes_scaler.pkl")
