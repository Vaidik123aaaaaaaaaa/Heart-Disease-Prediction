
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Scikit-learn imported successfully!")
print("All libraries are working correctly.")
# ============================================================
# TASK 1: LOAD THE DATASET
# ============================================================

df = pd.read_csv("heart.csv")

print("=" * 60)
print("HEART DISEASE DATASET")
print("=" * 60)

print("Original dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())


# ============================================================
# TASK 2: CUSTOM DUPLICATE COMPARISON ALGORITHM
# ============================================================

def find_duplicates_custom(data):

    duplicate_indices = []
    duplicate_groups = []

    # Convert dataframe into a list of rows
    rows = data.to_numpy()

    total_rows = len(rows)

    # Compare each row with every other row
    for i in range(total_rows):

        # Skip rows already identified as duplicates
        if i in duplicate_indices:
            continue

        current_group = [i]

        # Compare current row with remaining rows
        for j in range(i + 1, total_rows):

            # Compare every column manually
            same_row = True

            for k in range(data.shape[1]):

                value1 = rows[i][k]
                value2 = rows[j][k]

                # Handle missing values
                if pd.isna(value1) and pd.isna(value2):
                    continue

                # If values are different, rows are not duplicates
                if pd.isna(value1) or pd.isna(value2):
                    same_row = False
                    break

                if value1 != value2:
                    same_row = False
                    break

            # If all columns are equal
            if same_row:
                current_group.append(j)
                duplicate_indices.append(j)

        # Store duplicate group if it has more than one row
        if len(current_group) > 1:
            duplicate_groups.append(current_group)

    return duplicate_indices, duplicate_groups


# ============================================================
# TASK 3: FIND DUPLICATES
# ============================================================

duplicate_indices, duplicate_groups = find_duplicates_custom(df)

print("\n" + "=" * 60)
print("CUSTOM DUPLICATE DETECTION RESULTS")
print("=" * 60)

print("Total rows:", len(df))
print("Duplicate rows found:", len(duplicate_indices))
print("Unique rows:", len(df) - len(duplicate_indices))

print("\nDuplicate groups:")

if len(duplicate_groups) == 0:
    print("No duplicate rows found.")

else:
    for group in duplicate_groups:
        print("Duplicate row positions:", group)


# ============================================================
# TASK 4: DISPLAY DUPLICATE ROWS
# ============================================================

print("\n" + "=" * 60)
print("DUPLICATE RECORDS")
print("=" * 60)

if len(duplicate_indices) > 0:

    duplicate_data = df.iloc[duplicate_indices]

    print(duplicate_data)

else:
    print("No duplicate records to display.")


# ============================================================
# TASK 5: REMOVE DUPLICATES MANUALLY
# ============================================================

# Keep the first occurrence
# Remove later repeated rows by their positions

clean_df = df.copy()

if len(duplicate_indices) > 0:

    keep_indices = []

    for i in range(len(df)):

        if i not in duplicate_indices:
            keep_indices.append(i)

    clean_df = df.iloc[keep_indices].copy()

print("\n" + "=" * 60)
print("AFTER MANUAL DUPLICATE REMOVAL")
print("=" * 60)

print("Original rows:", len(df))
print("Rows removed:", len(duplicate_indices))
print("Clean rows:", len(clean_df))

print("\nClean dataset shape:", clean_df.shape)


# ============================================================
# TASK 6: SAVE CLEAN DATASET
# ============================================================

clean_df.to_csv("clean_heart.csv", index=False)

print("\nClean dataset saved as clean_heart.csv")


# ============================================================
# TASK 7: DATA INTEGRITY ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("DATA INTEGRITY ANALYSIS")
print("=" * 60)

original_rows = len(df)
clean_rows = len(clean_df)
removed_rows = original_rows - clean_rows

if original_rows > 0:

    duplicate_percentage = (removed_rows / original_rows) * 100

else:

    duplicate_percentage = 0

print("Original dataset rows:", original_rows)
print("Clean dataset rows:", clean_rows)
print("Removed duplicate rows:", removed_rows)

print("Duplicate percentage:",
      round(duplicate_percentage, 2), "%")

print("Original unique records:", clean_rows)


# ============================================================
# TASK 8: VISUALIZE DUPLICATE IMPACT
# ============================================================

labels = ["Original Dataset", "Clean Dataset"]

row_counts = [len(df), len(clean_df)]

plt.figure(figsize=(8, 5))

bars = plt.bar(labels, row_counts)

plt.title("Dataset Size Before and After Duplicate Removal")
plt.xlabel("Dataset")
plt.ylabel("Number of Rows")

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        str(int(height)),
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()


# ============================================================
# TASK 9: DUPLICATE COUNT PIE CHART
# ============================================================

unique_rows = len(clean_df)

plt.figure(figsize=(7, 7))

plt.pie(
    [unique_rows, removed_rows],
    labels=["Unique Rows", "Duplicate Rows"],
    autopct="%1.2f%%",
    startangle=90
)

plt.title("Unique Records vs Duplicate Records")

plt.tight_layout()
plt.show()


# ============================================================
# TASK 10: MACHINE LEARNING COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MACHINE LEARNING COMPARISON")
print("=" * 60)

# Automatically identify target column
possible_targets = [
    "target",
    "HeartDisease",
    "heart_disease",
    "output",
    "class"
]

target_column = None

for column in possible_targets:

    if column in clean_df.columns:
        target_column = column
        break

# If target column is not found, use last column
if target_column is None:

    target_column = clean_df.columns[-1]

print("Target column selected:", target_column)

# Features and target
X_original = df.drop(columns=[target_column])
y_original = df[target_column]

X_clean = clean_df.drop(columns=[target_column])
y_clean = clean_df[target_column]


# ============================================================
# FUNCTION TO TRAIN AND EVALUATE MODEL
# ============================================================

def train_model(X, y, model_name):

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    print("\n", model_name)
    print("-" * 40)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return accuracy


# Train on original data
original_accuracy = train_model(
    X_original,
    y_original,
    "MODEL USING ORIGINAL DATA"
)

# Train on cleaned data
clean_accuracy = train_model(
    X_clean,
    y_clean,
    "MODEL USING CLEANED DATA"
)


# ============================================================
# TASK 11: COMPARE MACHINE LEARNING RESULTS
# ============================================================

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print("Original data accuracy:",
      round(original_accuracy * 100, 2), "%")

print("Clean data accuracy:",
      round(clean_accuracy * 100, 2), "%")

accuracy_difference = clean_accuracy - original_accuracy

print("Accuracy difference:",
      round(accuracy_difference * 100, 2), "percentage points")


# ============================================================
# TASK 12: ACCURACY COMPARISON GRAPH
# ============================================================

model_names = ["Original Dataset", "Clean Dataset"]

accuracies = [
    original_accuracy * 100,
    clean_accuracy * 100
]

plt.figure(figsize=(8, 5))

bars = plt.bar(model_names, accuracies)

plt.title("Machine Learning Accuracy Before and After Cleaning")
plt.xlabel("Dataset")
plt.ylabel("Accuracy (%)")

plt.ylim(0, 100)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()


# ============================================================
# TASK 13: FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)

print("Original dataset:", df.shape)
print("Clean dataset:", clean_df.shape)
print("Duplicates removed:", removed_rows)
print("Duplicate percentage:", round(duplicate_percentage, 2), "%")

print("\nOriginal model accuracy:",
      round(original_accuracy * 100, 2), "%")

print("Clean model accuracy:",
      round(clean_accuracy * 100, 2), "%")

print("\nTask completed successfully!")
