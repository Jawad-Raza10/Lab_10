import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

# Read the Bank Marketing dataset
df = pd.read_csv("bank.csv", sep=";")

# Select the features required by the lab
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# First separate 60% training and 40% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)

# Split the temporary data equally into 20% validation and 20% test
X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("Train/validation/test rows:",
      len(X_train), "/", len(X_validation), "/", len(X_test))

# Use the same preprocessing steps for every candidate
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

candidates = []

# Try KNN with three neighbor settings
for neighbors in [3, 5, 9]:
    model = Pipeline([
        ("prepare", preprocessing),
        ("model", KNeighborsClassifier(n_neighbors=neighbors))
    ])
    model.fit(X_train, y_train)
    validation_prediction = model.predict(X_validation)
    score = f1_score(y_validation, validation_prediction, zero_division=0)
    candidates.append((score, "KNN", neighbors, model))
    print("KNN n_neighbors =", neighbors,
          "| Validation F1-score:", format(score, ".3f"))

# Try Decision Tree with three depth settings
for depth in [3, 5, 8]:
    model = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    model.fit(X_train, y_train)
    validation_prediction = model.predict(X_validation)
    score = f1_score(y_validation, validation_prediction, zero_division=0)
    candidates.append((score, "Decision Tree", depth, model))
    print("Decision Tree max_depth =", depth,
          "| Validation F1-score:", format(score, ".3f"))

# Select the candidate with the highest validation F1-score
best_score, best_name, best_setting, best_model = max(
    candidates, key=lambda item: item[0]
)
setting_name = "n_neighbors" if best_name == "KNN" else "max_depth"
print("\nChosen classifier:", best_name)
print("Selected setting:", setting_name, "=", best_setting)
print("Best validation F1-score:", format(best_score, ".3f"))

# Evaluate the selected pipeline only once on the untouched test data
test_prediction = best_model.predict(X_test)
test_probability = best_model.predict_proba(X_test)[:, 1]

print("\nFinal test results")
print("Confusion matrix:\n", confusion_matrix(y_test, test_prediction))
print("Precision:", format(precision_score(y_test, test_prediction, zero_division=0), ".3f"))
print("Recall:", format(recall_score(y_test, test_prediction, zero_division=0), ".3f"))
print("F1-score:", format(f1_score(y_test, test_prediction, zero_division=0), ".3f"))
print("ROC-AUC:", format(roc_auc_score(y_test, test_probability), ".3f"))

print("\nConclusion:")
print("False negatives are customers who actually subscribe but are predicted as non-subscribers.")
print("Recall measures how many actual subscribers are correctly identified; higher recall")
print("means fewer false negatives, which can be important for identifying potential customers.")
