
import pandas as pd
import numpy as np
import json
import os


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("heart.csv")

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)


# ==========================================
# STEP 2: IDENTIFY CATEGORICAL COLUMNS
# ==========================================

# Common categorical columns in Heart Disease Dataset
possible_categorical = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal"
]

# Select only columns available in the dataset
categorical_columns = [
    col for col in possible_categorical if col in df.columns
]

# Also identify other text-based categorical columns
for col in df.columns:
    if (
        df[col].dtype == "object"
        and col not in categorical_columns
        and col.lower() not in ["target", "output", "num"]
    ):
        categorical_columns.append(col)

# Do not encode the target column
target_columns = ["target", "output", "num"]

categorical_columns = [
    col for col in categorical_columns
    if col.lower() not in target_columns
]

print("\nCategorical Columns:")
print(categorical_columns)


# ==========================================
# STEP 3: CREATE CUSTOM ONE-HOT ENCODER
# ==========================================

class ManualOneHotEncoder:

    def __init__(self):
        self.categories = {}
        self.columns = []

    # Learn categories from training data
    def fit(self, data, columns):

        self.columns = columns

        for col in columns:

            unique_values = data[col].dropna().unique()

            # Store categories in sorted order
            self.categories[col] = sorted(
                [str(value) for value in unique_values]
            )

        return self

    # Convert categories into binary columns
    def transform(self, data):

        encoded_data = data.copy()

        for col in self.columns:

            known_categories = self.categories[col]

            # Create columns for known categories
            for category in known_categories:

                new_col = col + "_" + category

                encoded_data[new_col] = (
                    data[col].apply(
                        lambda x: int(
                            pd.notna(x) and str(x) == category
                        )
                    )
                )

            # Handle missing values
            missing_col = col + "_MISSING"

            encoded_data[missing_col] = (
                data[col].isna().astype(int)
            )

            # Handle unseen categories
            unknown_col = col + "_UNKNOWN"

            encoded_data[unknown_col] = (
                data[col].apply(
                    lambda x: int(
                        pd.notna(x)
                        and str(x) not in known_categories
                    )
                )
            )

            # Remove original categorical column
            encoded_data.drop(columns=[col], inplace=True)

        return encoded_data

    # Fit and transform together
    def fit_transform(self, data, columns):

        self.fit(data, columns)

        return self.transform(data)


# ==========================================
# STEP 4: APPLY MANUAL ONE-HOT ENCODING
# ==========================================

encoder = ManualOneHotEncoder()

encoded_df = encoder.fit_transform(
    df,
    categorical_columns
)

print("\nEncoded Dataset:")
print(encoded_df.head())


# ==========================================
# STEP 5: DISPLAY ENCODING CATEGORIES
# ==========================================

print("\nLearned Categories:")

for col, categories in encoder.categories.items():

    print(col, ":", categories)


# ==========================================
# STEP 6: SAVE ENCODED DATASET
# ==========================================

encoded_df.to_csv(
    "encoded_heart.csv",
    index=False
)

print("\nEncoded dataset saved successfully!")


# ==========================================
# STEP 7: SAVE ENCODER INFORMATION
# ==========================================

with open("encoder_categories.json", "w") as file:

    json.dump(
        encoder.categories,
        file,
        indent=4
    )

print("Encoder information saved successfully!")


# ==========================================
# STEP 8: TEST UNSEEN CATEGORIES
# ==========================================

# Create future sample data
future_data = pd.DataFrame({
    "sex": [1, 0],
    "cp": [0, 5],       # 5 is an unseen category
    "fbs": [0, 1],
    "restecg": [1, 0],
    "exang": [0, 1],
    "slope": [2, 3],    # 3 may be unseen
    "ca": [0, 4],       # 4 may be unseen
    "thal": [2, 7]      # 7 may be unseen
})

# Keep only the columns that exist in the original encoder
future_columns = [
    col for col in categorical_columns
    if col in future_data.columns
]

future_encoded = encoder.transform(
    future_data[future_columns]
)

print("\nFuture Data:")
print(future_data)

print("\nFuture Encoded Data:")
print(future_encoded)


# ==========================================
# STEP 9: VERIFY UNKNOWN CATEGORY HANDLING
# ==========================================

print("\nUnknown Category Columns:")

unknown_columns = [
    col for col in future_encoded.columns
    if col.endswith("_UNKNOWN")
]

print(future_encoded[unknown_columns])


# ==========================================
# STEP 10: FINAL INFORMATION
# ==========================================

print("\nOriginal Dataset Shape:", df.shape)

print("Encoded Dataset Shape:", encoded_df.shape)

print("\nOne-Hot Encoding Completed Successfully!")
