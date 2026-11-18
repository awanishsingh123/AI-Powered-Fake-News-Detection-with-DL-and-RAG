import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Loading feature data...")

features = pd.read_csv("feature_a2.csv")
articles = pd.read_csv("../RAG_LLM/climate_articles.csv").head(len(features))

if len(features) != len(articles):
    raise ValueError("Feature and article row counts do not match!")

# Original labels ko unchanged rakho
y = articles["label"].astype(int)

# Sirf numerical features use karo
X = features.drop(
    columns=["Index", "Label"],
    errors="ignore"
).select_dtypes(include=[np.number]).copy()

# Infinite values ko missing values mein convert karo
X = X.replace([np.inf, -np.inf], np.nan)

# Completely empty columns remove karo
X = X.dropna(axis=1, how="all")

if X.shape[1] == 0:
    raise ValueError("No usable numerical features found!")

print("Total articles:", len(X))
print("Total features:", X.shape[1])
print("Label distribution:", y.value_counts().to_dict())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Model pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

# Evaluation
predictions = model.predict(X_test)

print("\n========== MODEL RESULTS ==========")
print("Accuracy:", accuracy_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save model
joblib.dump(
    {
        "model": model,
        "feature_columns": X.columns.tolist()
    },
    "nlp_fake_news_model.joblib"
)

print("\nModel saved: nlp_fake_news_model.joblib")
