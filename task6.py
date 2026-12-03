import pandas as pd

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("heart.csv")

print("Original Dataset:")
print(df.head())

print("\nColumns:")
print(df.columns.tolist())


# ==========================================
# 2. MANUAL CATEGORY MAPPING
# ==========================================

manual_mapping = {

    "sex": {
        "0": 0,
        "1": 1,
        "female": 0,
        "male": 1
    },

    "cp": {
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "typical angina": 0,
        "atypical angina": 1,
        "non-anginal pain": 2,
        "asymptomatic": 3
    },

    "fbs": {
        "0": 0,
        "1": 1,
        "false": 0,
        "true": 1,
        "no": 0,
        "yes": 1
    },

    "restecg": {
        "0": 0,
        "1": 1,
        "2": 2,
        "normal": 0,
        "st-t abnormality": 1,
        "left ventricular hypertrophy": 2
    },

    "exang": {
        "0": 0,
        "1": 1,
        "no": 0,
        "yes": 1
    },

    "slope": {
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "upsloping": 0,
        "flat": 1,
        "downsloping": 2
    },

    "ca": {
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4
    },

    "thal": {
        "0": 0,
        "3": 1,
        "6": 2,
        "7": 3,
        "normal": 1,
        "fixed defect": 2,
        "reversible defect": 3
    }
}


# ==========================================
# 3. MANUAL ENCODING FUNCTION
# ==========================================

def encode_column(column, mapping):

    # Convert mapping keys to lowercase strings
    mapping = {
        str(key).strip().lower(): value
        for key, value in mapping.items()
    }

    encoded_column = []

    # Find next available number for unknown values
    next_number = max(mapping.values(), default=-1) + 1

    for value in column:

        # Missing value handling
        if pd.isna(value):
            encoded_column.append(-1)
            continue

        value_key = str(value).strip().lower()

        # Known category
        if value_key in mapping:
            encoded_column.append(mapping[value_key])

        # Unknown category
        else:
            mapping[value_key] = next_number

            print(
                f"Unknown value '{value}' "
                f"automatically encoded as {next_number}"
            )

            encoded_column.append(next_number)

            next_number += 1

    return encoded_column, mapping


# ==========================================
# 4. APPLY ENCODING TO COLUMNS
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

# Use only columns that are present in dataset
categorical_columns = [
    column for column in categorical_columns
    if column in df.columns
]

updated_mappings = {}

for column in categorical_columns:

    print(f"\nEncoding column: {column}")

    encoded_values, new_mapping = encode_column(
        df[column],
        manual_mapping[column]
    )

    df[column] = encoded_values

    updated_mappings[column] = new_mapping


# ==========================================
# 5. DISPLAY FINAL MAPPINGS
# ==========================================

print("\n========== FINAL MAPPINGS ==========")

for column, mapping in updated_mappings.items():

    print(f"\n{column}:")

    for category, number in mapping.items():
        print(f"{category} -> {number}")


# ==========================================
# 6. DISPLAY ENCODED DATASET
# ==========================================

print("\nEncoded Dataset:")
print(df.head(10))

print("\nData Types:")
print(df.dtypes)


# ==========================================
# 7. SAVE ENCODED DATASET
# ==========================================

df.to_csv("heart_encoded.csv", index=False)

print("\nEncoding Completed Successfully!")
print("File saved as heart_encoded.csv")