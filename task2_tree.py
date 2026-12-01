import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

# Read the Bank Marketing dataset
df = pd.read_csv("bank.csv", sep=";")

# Select inputs and target
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# Same stratified 80/20 split for both tree depths
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Preprocessing pipeline
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

def evaluate_tree(depth):
    tree = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    tree.fit(X_train, y_train)
    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, predicted, zero_division=0)
    recall = recall_score(y_test, predicted, zero_division=0)
    f1 = f1_score(y_test, predicted, zero_division=0)
    auc = roc_auc_score(y_test, probability)

    print("\nDecision Tree max_depth =", depth)
    print("Confusion matrix:\n", confusion_matrix(y_test, predicted))
    print("Precision:", format(precision, ".3f"))
    print("Recall:", format(recall, ".3f"))
    print("F1-score:", format(f1, ".3f"))
    print("ROC-AUC:", format(auc, ".3f"))
    return f1, auc

f1_4, auc_4 = evaluate_tree(4)
f1_8, auc_8 = evaluate_tree(8)

print("\nComparison")
print("Depth | F1-score | ROC-AUC")
print("4     |", format(f1_4, ".3f"), "|", format(auc_4, ".3f"))
print("8     |", format(f1_8, ".3f"), "|", format(auc_8, ".3f"))

if f1_4 > f1_8:
    print("Depth 4 has the better test F1-score.")
elif f1_8 > f1_4:
    print("Depth 8 has the better test F1-score.")
else:
    print("Both depths have the same test F1-score.")
