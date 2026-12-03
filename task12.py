# ============================================================
# HEART DISEASE PREDICTION
# CUSTOM CATEGORICAL ENCODING
# WITHOUT BUILT-IN ENCODING FUNCTIONS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

# ============================================================
# TASK 1: LOAD DATASET
# ============================================================

df = pd.read_csv("heart.csv")

print("=" * 60)
print("ORIGINAL DATASET")
print("=" * 60)

print(df.head())

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())


# ============================================================
# TASK 2: IDENTIFY TARGET COLUMN
# ==============================================================

possible_targets = [
    "target",
    "HeartDisease",
    "heart_disease",
    "output",
    "class"
]

target_column = None

for col in possible_targets:

    if col in df.columns:

        target_column = col
        break

# If target is not found, use the last column
if target_column is None:

    target_column = df.columns[-1]

print("\nTarget column:", target_column)


# ============================================================
# TASK 3: IDENTIFY CATEGORICAL COLUMNS
# ==============================================================

# Common categorical column names in heart disease datasets
categorical_names = [
    "sex",
    "cp",
    "chestpain",
    "chest_pain",
    "chestpain_type",
    "fbs",
    "restecg",
    "rest_ecg",
    "exang",
    "exerciseangina",
    "exercise_induced_angina",
    "slope",
    "ca",
    "thal",
    "thalassemia",
    "thalassemia_type"
]

# Convert column names to lowercase for matching
categorical_columns = []

for col in df.columns:

    if col == target_column:
        continue

    if col.lower() in categorical_names:

        categorical_columns.append(col)

    elif df[col].dtype == "object":

        categorical_columns.append(col)

    elif str(df[col].dtype) == "category":

        categorical_columns.append(col)

print("\nCategorical columns identified:")

print(categorical_columns)


# ============================================================
# TASK 4: CUSTOM ENCODING FUNCTION
# ==============================================================

def custom_encode_column(data, column, mapping=None):

    # If mapping is not provided, create an empty mapping
    if mapping is None:

        mapping = {}

    encoded_values = []

    unknown_categories = []

    missing_count = 0

    # Process each category
    for value in data[column]:

        # Handle missing values
        if pd.isna(value):

            encoded_values.append(-1)

            missing_count += 1

            continue

        # Convert category to string
        category = str(value).strip()

        # Handle empty strings
        if category == "":

            encoded_values.append(-1)

            missing_count += 1

            continue

        # If category already exists in mapping
        if category in mapping:

            encoded_values.append(mapping[category])

        else:

            # Dynamically assign new numerical value
            new_code = len(mapping)

            mapping[category] = new_code

            encoded_values.append(new_code)

            unknown_categories.append(category)

    return encoded_values, mapping, unknown_categories, missing_count


# ============================================================
# TASK 5: MANUALLY ENCODE ALL CATEGORICAL COLUMNS
# ==============================================================

encoded_df = df.copy()

encoding_mappings = {}

unknown_category_report = {}

missing_category_report = {}

for column in categorical_columns:

    print("\nEncoding column:", column)

    # Create manual mapping
    mapping = {}

    # Apply custom encoding function
    encoded_values, mapping, unknown_categories, missing_count = (
        custom_encode_column(
            encoded_df,
            column,
            mapping
        )
    )

    # Replace categorical values with numerical values
    encoded_df[column] = encoded_values

    # Save mapping
    encoding_mappings[column] = mapping

    # Store unknown categories
    unknown_category_report[column] = unknown_categories

    # Store missing count
    missing_category_report[column] = missing_count

    print("Category mapping:", mapping)

    print("Unknown categories:", unknown_categories)

    print("Missing values:", missing_count)


# ============================================================
# TASK 6: DISPLAY ENCODED DATASET
# ==============================================================

print("\n" + "=" * 60)
print("ENCODED DATASET")
print("=" * 60)

print(encoded_df.head(10))

print("\nEncoded dataset shape:", encoded_df.shape)


# ============================================================
# TASK 7: SAVE ENCODED DATASET
# ==============================================================

encoded_df.to_csv(
    "encoded_heart.csv",
    index=False
)

print("\nEncoded dataset saved as encoded_heart.csv")


# ============================================================
# TASK 8: SAVE CATEGORY MAPPINGS
# ==============================================================

with open(
    "encoding_mappings.json",
    "w"
) as file:

    json.dump(
        encoding_mappings,
        file,
        indent=4
    )

print("Mappings saved as encoding_mappings.json")


# ============================================================
# TASK 9: DISPLAY ENCODING SUMMARY
# ==============================================================

print("\n" + "=" * 60)
print("ENCODING SUMMARY")
print("=" * 60)

for column in categorical_columns:

    print("\nColumn:", column)

    print("Original categories:")

    print(df[column].unique())

    print("Encoded categories:")

    print(encoded_df[column].unique())

    print("Mapping:")

    print(encoding_mappings[column])


# ============================================================
# TASK 10: VISUALIZE ENCODING
# ==============================================================

if len(categorical_columns) > 0:

    column = categorical_columns[0]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    fig.patch.set_facecolor("#F4F7FA")

    # Original category frequency
    original_counts = df[column].value_counts(
        dropna=False
    )

    axes[0].bar(
        [str(x) for x in original_counts.index],
        original_counts.values,
        color="#3498DB",
        edgecolor="black"
    )

    axes[0].set_title(
        f"Original Categories: {column}"
    )

    axes[0].set_xlabel("Category")

    axes[0].set_ylabel("Frequency")

    axes[0].grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    # Encoded category frequency
    encoded_counts = encoded_df[column].value_counts(
        dropna=False
    )

    axes[1].bar(
        [str(x) for x in encoded_counts.index],
        encoded_counts.values,
        color="#2ECC71",
        edgecolor="black"
    )

    axes[1].set_title(
        f"Encoded Categories: {column}"
    )

    axes[1].set_xlabel("Encoded Value")

    axes[1].set_ylabel("Frequency")

    axes[1].grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "categorical_encoding_visualization.png",
        dpi=300
    )

    plt.show()


# ============================================================
# TASK 11: FINAL RESULT
# ==============================================================

print("\n" + "=" * 60)

print("CUSTOM CATEGORICAL ENCODING COMPLETED!")

print("=" * 60)

print("Original dataset:", df.shape)

print("Encoded dataset:", encoded_df.shape)

print("Categorical columns encoded:", categorical_columns)

print("\nGenerated files:")

print("1. encoded_heart.csv")

print("2. encoding_mappings.json")

print("3. categorical_encoding_visualization.png")

print("\nTask completed successfully!")