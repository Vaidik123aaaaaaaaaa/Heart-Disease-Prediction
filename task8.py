
import pandas as pd
import numpy as np


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("heart.csv")

print("\nORIGINAL DATASET")
print(df.head())

print("\nDATASET COLUMNS")
print(df.columns.tolist())


# ==========================================
# 2. IDENTIFY CATEGORICAL COLUMNS
# ==========================================

categorical_columns = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal"
]

# Select only columns available in dataset
categorical_columns = [
    col for col in categorical_columns
    if col in df.columns
]

print("\nCATEGORICAL COLUMNS:")
print(categorical_columns)


# ==========================================
# 3. CREATE CUSTOM ONE-HOT ENCODER
# ==========================================

class ManualOneHotEncoder:

    def __init__(self):

        # Store categories for each column
        self.category_mapping = {}

        self.is_fitted = False

    # --------------------------------------
    # FIT FUNCTION
    # --------------------------------------

    def fit(self, data, columns):

        self.category_mapping = {}

        for col in columns:

            unique_categories = []

            for value in data[col]:

                # Handle missing values
                if pd.isna(value):
                    category = "__MISSING__"

                else:
                    category = str(value).strip().lower()

                # Store unique categories manually
                if category not in unique_categories:
                    unique_categories.append(category)

            self.category_mapping[col] = unique_categories

        self.is_fitted = True

        print("\nCategories learned successfully!")

        return self

    # --------------------------------------
    # TRANSFORM FUNCTION
    # --------------------------------------

    def transform(self, data, update_categories=True):

        if not self.is_fitted:
            raise ValueError("Please call fit() first.")

        result = data.drop(
            columns=list(self.category_mapping.keys())
        ).copy()

        for col, categories in self.category_mapping.items():

            if col not in data.columns:
                raise ValueError(
                    f"Column '{col}' is missing from new data."
                )

            # Convert values into consistent categories
            values = []

            for value in data[col]:

                if pd.isna(value):
                    values.append("__MISSING__")
                else:
                    values.append(
                        str(value).strip().lower()
                    )

            # Detect new unseen categories
            for category in values:

                if category not in categories:

                    if update_categories:

                        categories.append(category)

                        print(
                            f"New category '{category}' "
                            f"found in column '{col}'. "
                            f"New column will be created."
                        )

                    else:

                        print(
                            f"Unknown category '{category}' "
                            f"in column '{col}'. "
                            f"Encoded as all zeros."
                        )

            # Create one-hot columns manually
            for category in categories:

                new_column = f"{col}_{category}"

                result[new_column] = [
                    1 if value == category else 0
                    for value in values
                ]

        return result


# ==========================================
# 4. CREATE ENCODER OBJECT
# ==========================================

encoder = ManualOneHotEncoder()


# ==========================================
# 5. FIT ENCODER
# ==========================================

encoder.fit(
    df,
    categorical_columns
)


# ==========================================
# 6. TRANSFORM ORIGINAL DATASET
# ==========================================

encoded_df = encoder.transform(
    df,
    update_categories=True
)

print("\nONE-HOT ENCODED DATASET")
print(encoded_df.head())


# ==========================================
# 7. DISPLAY CATEGORY MAPPING
# ==========================================

print("\nCATEGORY MAPPING")

for column, categories in encoder.category_mapping.items():

    print("\nColumn:", column)

    for category in categories:
        print(category, "->", column + "_" + category)


# ==========================================
# 8. SAVE ENCODED DATASET
# ==========================================

encoded_df.to_csv(
    "heart_onehot_encoded.csv",
    index=False
)

print("\nOriginal dataset encoded successfully!")

print("File saved: heart_onehot_encoded.csv")


# ==========================================
# 9. TEST UNKNOWN CATEGORIES
# ==========================================

print("\nTESTING NEW UNSEEN CATEGORIES")

# Create sample future data using the
# same columns as the original dataset

future_data = df.head(3).copy()

# Introduce a new category for testing
if "sex" in future_data.columns:

    future_data.iloc[0,
        future_data.columns.get_loc("sex")] = 5

# Transform future data
future_encoded = encoder.transform(
    future_data,
    update_categories=True
)

print("\nFUTURE ENCODED DATA:")
print(future_encoded.head())

print("\nUPDATED CATEGORY MAPPING:")
print(encoder.category_mapping)


# ==========================================
# 10. SAVE FUTURE ENCODED DATA
# ==========================================

future_encoded.to_csv(
    "future_heart_encoded.csv",
    index=False
)

print("\nFuture data encoded successfully!")

print("File saved: future_heart_encoded.csv")


# ==========================================
# 11. FINAL RESULT
# ==========================================

print("\n====================================")
print("MANUAL ONE-HOT ENCODING COMPLETED!")
print("====================================")
