
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from decision_tree import DecisionTreeScratch


# ====================================
# STEP 1: LOAD DATASET
# ====================================

df = pd.read_csv("heart.csv")

print("Dataset Loaded Successfully")
print(df.head())

print("Dataset Shape:", df.shape)


# ====================================
# STEP 2: FIND TARGET COLUMN
# ====================================

if "target" in df.columns:
    target_column = "target"

elif "num" in df.columns:
    target_column = "num"

else:
    raise ValueError(
        "Target column not found. "
        "Please check your dataset."
    )


# ====================================
# STEP 3: PREPROCESSING
# ====================================

# Convert target into binary classes
# 0 = No heart disease
# 1 = Heart disease

y = df[target_column].copy()

y = y.apply(
    lambda value: 0 if value == 0 else 1
)

X = df.drop(columns=[target_column])

# Replace missing values
X = X.replace(
    ["?", "NA", "N/A", "null", ""],
    np.nan
)

# Convert columns into numeric where possible
X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

# Fill missing values using median
X = X.fillna(X.median())

# Remove constant columns
X = X.loc[:, X.nunique() > 1]

# Save feature names
feature_names = X.columns.tolist()

# Convert into NumPy arrays
X = X.to_numpy(dtype=float)
y = y.to_numpy(dtype=int)


# ====================================
# STEP 4: TRAIN TEST SPLIT
# ====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ====================================
# STEP 5: TRAIN MANUAL DECISION TREE
# ====================================

tree_model = DecisionTreeScratch(
    max_depth=5,
    min_samples_split=5
)

tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)


# ====================================
# STEP 6: TRAIN LOGISTIC REGRESSION
# ====================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logistic_model = LogisticRegression(
    max_iter=1000
)

logistic_model.fit(
    X_train_scaled,
    y_train
)

logistic_predictions = logistic_model.predict(
    X_test_scaled
)


# ====================================
# STEP 7: MODEL COMPARISON
# ====================================

def evaluate_model(name, y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    print("\n==============================")
    print(name)
    print("==============================")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            zero_division=0
        )
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


tree_results = evaluate_model(
    "Manual Decision Tree",
    y_test,
    tree_predictions
)

logistic_results = evaluate_model(
    "Logistic Regression",
    y_test,
    logistic_predictions
)


# ====================================
# STEP 8: COMPARISON TABLE
# ====================================

comparison = pd.DataFrame(
    {
        "Decision Tree": tree_results,
        "Logistic Regression": logistic_results
    }
)

print("\nFINAL MODEL COMPARISON")
print(comparison)


# ====================================
# STEP 9: DECISION TREE PATHS
# ====================================

print("\nDECISION TREE FEATURE PATHS")

tree_model.print_tree(
    feature_names=feature_names
)


# ====================================
# STEP 10: LOGISTIC REGRESSION
# FEATURE COEFFICIENTS
# ====================================

print("\nLOGISTIC REGRESSION FEATURE COEFFICIENTS")

coefficients = logistic_model.coef_[0]

for name, coefficient in zip(
    feature_names,
    coefficients
):

    print(
        name,
        "->",
        round(coefficient, 4)
    )


# ====================================
# STEP 11: MOST IMPORTANT FEATURES
# ====================================

print("\nFEATURE IMPORTANCE FROM TREE")

importance = {}

def collect_importance(node):

    if node["leaf"]:
        return

    feature = node["feature"]

    importance[feature] = (
        importance.get(feature, 0) + 1
    )

    collect_importance(node["left"])
    collect_importance(node["right"])


collect_importance(tree_model.tree)

for feature, count in sorted(
    importance.items(),
    key=lambda item: item[1],
    reverse=True
):

    print(
        feature_names[feature],
        "->",
        count,
        "splits"
    )



