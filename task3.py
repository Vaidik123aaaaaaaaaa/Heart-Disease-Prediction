
import pandas as pd
import numpy as np
import math
import os

from sklearn.impute import SimpleImputer, KNNImputer

print("All libraries imported successfully!")

# ==========================================
# 1. CREATE OUTPUT FOLDER
# ==========================================

os.makedirs("outputs", exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "heart.csv",
    na_values=["?", "NA", "N/A", "null", "NULL", ""]
)

print("\n========== ORIGINAL DATASET ==========")
print(df.head())
print("\nRows and Columns:", df.shape)

# ==========================================
# 3. MANUAL MISSING VALUE DETECTION
# ==========================================

# We are NOT using .isna() or .dropna()

def check_missing(value):

    if value is None:
        return True

    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return True

    if isinstance(value, str):
        if value.strip().lower() in ["", "?", "na", "n/a", "null"]:
            return True

    return False


print("\n========== MISSING VALUE REPORT ==========")

missing_report = {}
total_missing = 0

for column in df.columns:

    count = 0

    for value in df[column]:

        if check_missing(value):
            count += 1

    missing_report[column] = count
    total_missing += count

    print(column, ":", count)

print("\nTotal Missing Values:", total_missing)

# ==========================================
# 4. IDENTIFY NUMERIC AND CATEGORICAL COLUMNS
# ==========================================

numeric_columns = []
categorical_columns = []

for column in df.columns:

    valid_values = []

    for value in df[column]:

        if not check_missing(value):
            valid_values.append(value)

    if len(valid_values) == 0:
        continue

    all_numeric = True

    for value in valid_values:

        try:
            float(value)
        except (ValueError, TypeError):
            all_numeric = False
            break

    if all_numeric:
        numeric_columns.append(column)
        df[column] = pd.to_numeric(df[column], errors="coerce")
    else:
        categorical_columns.append(column)

print("\nNumeric Columns:", numeric_columns)
print("Categorical Columns:", categorical_columns)

# ==========================================
# 5. SELECT TARGET COLUMN
# ==========================================

# Change this if your target column has another name.
# Example: target, output, num, HeartDisease

target_column = "target"

if target_column not in df.columns:
    print("\nWARNING: 'target' column not found.")
    print("Change target_column to your actual target column name.")
    target_column = None

# Do not impute the target column.
feature_columns = [
    col for col in df.columns
    if col != target_column
]

numeric_features = [
    col for col in numeric_columns
    if col in feature_columns
]

categorical_features = [
    col for col in categorical_columns
    if col in feature_columns
]

# Skip columns that contain no available values.
usable_numeric = [
    col for col in numeric_features
    if missing_report[col] < len(df)
]

usable_categorical = [
    col for col in categorical_features
    if missing_report[col] < len(df)
]

# ==========================================
# 6. FUNCTION FOR NUMERIC IMPUTATION
# ==========================================

def numeric_imputation(data, columns, strategy):

    result = data.copy()

    if len(columns) > 0:

        imputer = SimpleImputer(strategy=strategy)

        result[columns] = imputer.fit_transform(
            result[columns]
        )

    return result


# ==========================================
# 7. MEAN IMPUTATION
# ==========================================

mean_df = df.copy()

mean_df = numeric_imputation(
    mean_df,
    usable_numeric,
    "mean"
)

# Fill categorical missing values using mode.
for column in usable_categorical:

    imputer = SimpleImputer(strategy="most_frequent")

    mean_df[[column]] = imputer.fit_transform(
        mean_df[[column]]
    )

print("\nMean Imputation Completed!")

# ==========================================
# 8. MEDIAN IMPUTATION
# ==========================================

median_df = df.copy()

median_df = numeric_imputation(
    median_df,
    usable_numeric,
    "median"
)

for column in usable_categorical:

    imputer = SimpleImputer(strategy="most_frequent")

    median_df[[column]] = imputer.fit_transform(
        median_df[[column]]
    )

print("Median Imputation Completed!")

# ==========================================
# 9. MODE IMPUTATION
# ==========================================

mode_df = df.copy()

for column in feature_columns:

    # Skip columns that have no available values.
    if missing_report[column] == len(df):
        continue

    imputer = SimpleImputer(strategy="most_frequent")

    mode_df[[column]] = imputer.fit_transform(
        mode_df[[column]]
    )

print("Mode Imputation Completed!")

# ==========================================
# 10. KNN IMPUTATION
# ==========================================

knn_df = df.copy()

if len(usable_numeric) > 0:

    knn_imputer = KNNImputer(n_neighbors=5)

    knn_df[usable_numeric] = knn_imputer.fit_transform(
        knn_df[usable_numeric]
    )

# Fill categorical values using mode.
for column in usable_categorical:

    imputer = SimpleImputer(strategy="most_frequent")

    knn_df[[column]] = imputer.fit_transform(
        knn_df[[column]]
    )

print("KNN Imputation Completed!")

# ==========================================
# 11. MANUALLY COUNT MISSING VALUES AGAIN
# ==========================================

def count_missing_values(data):

    total = 0

    for column in data.columns:

        for value in data[column]:

            if check_missing(value):
                total += 1

    return total


print("\n========== AFTER IMPUTATION ==========")

print("Original Missing Values:", count_missing_values(df))
print("Mean Missing Values:", count_missing_values(mean_df))
print("Median Missing Values:", count_missing_values(median_df))
print("Mode Missing Values:", count_missing_values(mode_df))
print("KNN Missing Values:", count_missing_values(knn_df))

# ==========================================
# 12. SAVE CLEANED DATASETS
# ==========================================

mean_df.to_csv("outputs/heart_mean.csv", index=False)

median_df.to_csv("outputs/heart_median.csv", index=False)

mode_df.to_csv("outputs/heart_mode.csv", index=False)

knn_df.to_csv("outputs/heart_knn.csv", index=False)

print("\nAll cleaned datasets saved successfully!")

# ==========================================
# 13. CREATE COMPARISON REPORT
# ==========================================

report = pd.DataFrame({
    "Method": [
        "Original",
        "Mean",
        "Median",
        "Mode",
        "KNN"
    ],

    "Missing Values": [
        count_missing_values(df),
        count_missing_values(mean_df),
        count_missing_values(median_df),
        count_missing_values(mode_df),
        count_missing_values(knn_df)
    ]
})

print("\n========== COMPARISON REPORT ==========")
print(report)

report.to_csv(
    "outputs/imputation_report.csv",
    index=False
)

print("\n========== TASK COMPLETED ==========")
