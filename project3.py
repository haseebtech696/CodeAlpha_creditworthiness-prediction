
# Disease Prediction from Medical Data

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb


# Load Dataset (Local CSV)

df = pd.read_csv("project3.csv")

# Display basic info
print("Dataset Shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe())


# Exploratory Data Analysis (EDA)

plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

sns.countplot(x='target', data=df)
plt.title("Distribution of Disease Outcome")
plt.show()


# Data Cleaning

print("Missing Values:\n", df.isnull().sum())


# Feature Selection & Preprocessing

X = df.drop('target', axis=1)
y = df['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


# Model Training

models = {
    "SVM": SVC(kernel='linear', probability=True),
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n{name} Results:")
    print("Accuracy:", acc)
    print("Classification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap='Blues')
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# Compare Model Accuracy

plt.figure(figsize=(8, 5))
sns.barplot(x=list(results.keys()), y=list(results.values()))
plt.title("Model Comparison: Accuracy")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.show()


# Predict for New Patient

new_patient = np.array([[55, 1, 2, 140, 230, 0, 1, 150, 0, 2.3, 3, 0, 2]])
new_patient_scaled = scaler.transform(new_patient)

pred = models['Random Forest'].predict(new_patient_scaled)[0]
prob = models['Random Forest'].predict_proba(new_patient_scaled)[0][1]

print(f"\nPrediction for New Patient: {'Disease Detected' if pred == 1 else 'No Disease'}")
print(f"Probability of Disease: {prob * 100:.2f}%")
