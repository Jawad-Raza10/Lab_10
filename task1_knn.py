import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

# Read the Bank Marketing dataset (semicolon-separated)
df = pd.read_csv("bank.csv", sep=";")
print("Dataset rows:", len(df))

# Select inputs and target
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 80% training and 20% testing, preserving class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("Train/test rows:", len(X_train), "/", len(X_test))

# Preprocessing pipeline
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# KNN pipeline
knn = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3))
])
knn.fit(X_train, y_train)

# Evaluate on the test set
predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

print("Confusion matrix:\n", confusion_matrix(y_test, predicted))
print("Precision:", format(precision_score(y_test, predicted, zero_division=0), ".3f"))
print("Recall:", format(recall_score(y_test, predicted, zero_division=0), ".3f"))
print("F1-score:", format(f1_score(y_test, predicted, zero_division=0), ".3f"))
print("ROC-AUC:", format(roc_auc_score(y_test, probability), ".3f"))

print("\nFalse Positive (FP): The model predicts that a customer will subscribe (yes),")
print("but the customer actually does not subscribe (no).")
print("False Negative (FN): The model predicts that a customer will not subscribe (no),")
print("but the customer actually subscribes (yes).")
