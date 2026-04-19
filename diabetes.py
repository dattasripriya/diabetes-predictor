"""
Diabetes Prediction — Step 1: Build
=====================================
Algorithm : Decision Tree + Random Forest
Dataset   : Pima Indians Diabetes (built-in via sklearn / downloaded)
Concepts  : Classification, Gini impurity, bagging, feature importance,
            confusion matrix, precision, recall, F1, cross-validation
"""

# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
import pickle
import warnings
warnings.filterwarnings('ignore')


# ── 2. LOAD DATASET ───────────────────────────────────────────────────────────
# Pima Indians Diabetes dataset
# 768 patients, 8 features, binary target: 1=diabetic, 0=not diabetic

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
]

print("Loading Pima Indians Diabetes dataset...")
df = pd.read_csv(url, names=cols)

print(f"Shape  : {df.shape}")
print(f"Diabetic patients    : {df['Outcome'].sum()} ({df['Outcome'].mean()*100:.1f}%)")
print(f"Non-diabetic patients: {(df['Outcome']==0).sum()} ({(1-df['Outcome'].mean())*100:.1f}%)")
print(f"\nFirst 5 rows:")
print(df.head())


# ── 3. FEATURE DESCRIPTIONS ───────────────────────────────────────────────────
print("\n── Feature descriptions ──")
info = {
    'Pregnancies'             : 'Number of times pregnant',
    'Glucose'                 : 'Plasma glucose concentration (mg/dL)',
    'BloodPressure'           : 'Diastolic blood pressure (mm Hg)',
    'SkinThickness'           : 'Triceps skin fold thickness (mm)',
    'Insulin'                 : '2-Hour serum insulin (mu U/ml)',
    'BMI'                     : 'Body mass index',
    'DiabetesPedigreeFunction': 'Diabetes pedigree function (family history)',
    'Age'                     : 'Age in years',
}
for f, d in info.items():
    print(f"  {f:<28} → {d}")


# ── 4. DATA PREPROCESSING ─────────────────────────────────────────────────────
# IMPORTANT: Some features have 0 values that are biologically impossible.
# Glucose=0, BloodPressure=0, BMI=0 cannot be real — they are missing values!
# Replace them with the column median.

print("\n── Handling impossible zero values ──")
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    zeros = (df[col] == 0).sum()
    if zeros > 0:
        median_val = df[df[col] != 0][col].median()
        df[col] = df[col].replace(0, median_val)
        print(f"  {col:<20}: replaced {zeros} zeros with median {median_val:.1f}")

print(f"\nAfter cleaning — missing values: {df.isnull().sum().sum()}")
print(f"\nBasic stats after cleaning:")
print(df.describe().round(2))


# ── 5. SPLIT DATA ─────────────────────────────────────────────────────────────
X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# stratify=y → keeps same class ratio in train and test

print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")
print(f"Train diabetic %: {y_train.mean()*100:.1f}%")
print(f"Test diabetic %:  {y_test.mean()*100:.1f}%")


# ── 6. FEATURE SCALING ────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


# ── 7. MODEL A: DECISION TREE ─────────────────────────────────────────────────
# A decision tree makes predictions by asking a series of yes/no questions.
# "Is Glucose > 127?" → Yes → "Is BMI > 29?" → ...
#
# It learns the BEST questions by minimising Gini impurity at each split.
# Gini impurity = how mixed the classes are at a node.
# Pure node (all one class) → Gini = 0 (perfect split!)
# Mixed node (50/50) → Gini = 0.5 (worst split)
#
# max_depth limits how many questions it can ask → prevents overfitting

print("\n── Decision Tree ──")
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_model.fit(X_train_scaled, y_train)
dt_preds = dt_model.predict(X_test_scaled)
dt_proba = dt_model.predict_proba(X_test_scaled)[:, 1]

dt_acc = accuracy_score(y_test, dt_preds)
dt_auc = roc_auc_score(y_test, dt_proba)
print(f"Accuracy : {dt_acc:.4f}")
print(f"ROC-AUC  : {dt_auc:.4f}  (1.0 = perfect, 0.5 = random)")
print(f"\nClassification report:")
print(classification_report(y_test, dt_preds, target_names=['No Diabetes', 'Diabetes']))

# Print the top of the decision tree (first 3 levels)
print("\n── Top of decision tree (first 3 levels) ──")
tree_rules = export_text(dt_model, feature_names=list(X.columns), max_depth=3)
print(tree_rules)


# ── 8. CONFUSION MATRIX ───────────────────────────────────────────────────────
# For medical diagnosis, the confusion matrix is critical:
# True Positive  (TP): correctly predicted diabetic   → good
# True Negative  (TN): correctly predicted healthy    → good
# False Positive (FP): predicted diabetic, actually healthy → unnecessary treatment
# False Negative (FN): predicted healthy, actually diabetic → DANGEROUS! missed case

print("── Confusion Matrix (Decision Tree) ──")
cm = confusion_matrix(y_test, dt_preds)
print(f"                  Predicted Healthy  Predicted Diabetic")
print(f"Actual Healthy    {cm[0][0]:>17}  {cm[0][1]:>17}  ← False Positives")
print(f"Actual Diabetic   {cm[1][0]:>17}  {cm[1][1]:>17}  ← False Negatives (dangerous!)")


# ── 9. MODEL B: RANDOM FOREST ────────────────────────────────────────────────
# Random Forest builds MANY decision trees (n_estimators=100 by default).
# Each tree is trained on a RANDOM subset of data (bagging) and
# a RANDOM subset of features at each split.
#
# Final prediction = majority vote of all 100 trees.
# Why is this better?
#   - One tree might overfit; 100 diverse trees average out errors
#   - Bagging reduces variance → more stable predictions
#   - This is called "ensemble learning"

print("\n── Random Forest ──")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
rf_model.fit(X_train_scaled, y_train)
rf_preds = rf_model.predict(X_test_scaled)
rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

rf_acc = accuracy_score(y_test, rf_preds)
rf_auc = roc_auc_score(y_test, rf_proba)
print(f"Accuracy : {rf_acc:.4f}")
print(f"ROC-AUC  : {rf_auc:.4f}")
print(f"\nClassification report:")
print(classification_report(y_test, rf_preds, target_names=['No Diabetes', 'Diabetes']))


# ── 10. FEATURE IMPORTANCE ────────────────────────────────────────────────────
# Random Forest tells us which features were most useful across all 100 trees.
# Higher importance = more useful for splitting → stronger predictor of diabetes.

print("── Feature importance (Random Forest) ──")
importance_df = pd.DataFrame({
    'Feature'   : X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

for _, row in importance_df.iterrows():
    bar = '█' * int(row['Importance'] * 40)
    print(f"  {row['Feature']:<28} {row['Importance']:.3f}  {bar}")


# ── 11. CROSS-VALIDATION ──────────────────────────────────────────────────────
# Cross-validation splits data into 5 folds, trains on 4, tests on 1,
# rotates through all 5 combinations → more reliable accuracy estimate
# than a single train/test split.

print("\n── 5-Fold Cross-validation (Random Forest) ──")
cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=5, scoring='accuracy')
print(f"Fold scores : {[round(s,3) for s in cv_scores]}")
print(f"Mean        : {cv_scores.mean():.4f}")
print(f"Std dev     : {cv_scores.std():.4f}  (lower = more stable)")


# ── 12. MODEL COMPARISON ──────────────────────────────────────────────────────
print("\n── Model comparison ──")
print(f"{'Model':<20} {'Accuracy':>10} {'ROC-AUC':>10}")
print("-" * 42)
print(f"{'Decision Tree':<20} {dt_acc:>10.4f} {dt_auc:>10.4f}")
print(f"{'Random Forest':<20} {rf_acc:>10.4f} {rf_auc:>10.4f}")


# ── 13. PREDICT A SINGLE PATIENT ──────────────────────────────────────────────
def predict_patient(pregnancies, glucose, blood_pressure, skin_thickness,
                    insulin, bmi, dpf, age):
    """Predict diabetes risk for a single patient."""
    features = np.array([[pregnancies, glucose, blood_pressure,
                          skin_thickness, insulin, bmi, dpf, age]])
    scaled   = scaler.transform(features)
    pred     = rf_model.predict(scaled)[0]
    proba    = rf_model.predict_proba(scaled)[0]
    result   = "DIABETIC" if pred == 1 else "NOT DIABETIC"
    print(f"\nPrediction : {result}")
    print(f"Confidence : No Diabetes={proba[0]*100:.1f}%  Diabetes={proba[1]*100:.1f}%")
    return pred, proba

print("\n── Sample predictions ──")
print("High-risk patient:")
predict_patient(6, 148, 72, 35, 0, 33.6, 0.627, 50)

print("\nLow-risk patient:")
predict_patient(1, 85, 66, 29, 0, 26.6, 0.351, 31)


# ── 14. SAVE FOR STEP 2 ───────────────────────────────────────────────────────
print("\nSaving model artifacts...")
with open('diabetes_model.pkl',  'wb') as f: pickle.dump(rf_model, f)
with open('diabetes_scaler.pkl', 'wb') as f: pickle.dump(scaler,   f)
print("Saved: diabetes_model.pkl, diabetes_scaler.pkl")
print("Ready for Step 2: Deploy!")