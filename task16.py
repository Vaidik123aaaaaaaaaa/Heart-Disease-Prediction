
import pandas as pd
import numpy as np
import os
import csv
import gzip


# ==========================================
# STEP 1: LOAD PROCESSED DATASET
# ==========================================

# Use the dataset generated in your previous
# feature engineering practical.

if os.path.exists("heart_with_risk.csv"):
    input_file = "heart_with_risk.csv"
else:
    input_file = "heart.csv"

output_file = "processed_heart.csv"

df = pd.read_csv(input_file)

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)


# ==========================================
# STEP 2: CHECK DATASET INFORMATION
# ==========================================

print("\nColumn Names:")
print(list(df.columns))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)


# ==========================================
# STEP 3: HANDLE MISSING VALUES
# ==========================================

# Replace infinite values with missing values
df = df.replace([np.inf, -np.inf], np.nan)

# Fill missing numeric columns with median
for col in df.columns:

    if pd.api.types.is_numeric_dtype(df[col]):

        median_value = df[col].median()

        if pd.notna(median_value):
            df[col] = df[col].fillna(median_value)
        else:
            df[col] = df[col].fillna(0)

    else:
        # Fill missing text values
        df[col] = df[col].fillna("Unknown")


# ==========================================
# STEP 4: MANUAL VALUE FORMATTING
# ==========================================

def format_value(value):

    # Handle missing values
    if pd.isna(value):
        return ""

    # Handle Boolean values
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"

    # Handle integers
    if isinstance(value, (int, np.integer)):
        return str(value)

    # Handle floating-point numbers
    if isinstance(value, (float, np.floating)):

        if not np.isfinite(value):
            return ""

        # Remove unnecessary decimal digits
        # while preserving useful numerical precision
        formatted = format(float(value), ".15g")

        return formatted

    # Handle text values
    return str(value)


# ==========================================
# STEP 5: MANUAL CSV FIELD ENCODING
# ==========================================

def escape_csv_field(value):

    value = format_value(value)

    # Quote fields containing comma, quote,
    # newline or leading/trailing whitespace
    if (
        "," in value
        or '"' in value
        or "\n" in value
        or "\r" in value
        or value != value.strip()
    ):

        # Double internal quotation marks
        value = value.replace('"', '""')

        # Add quotation marks around the field
        value = '"' + value + '"'

    return value


# ==========================================
# STEP 6: MANUAL CSV WRITING FUNCTION
# ==========================================

def manual_csv_writer(data, filename):

    # Get column names
    columns = list(data.columns)

    total_rows = 0

    # Open file using buffered writing
    with open(
        filename,
        "w",
        encoding="utf-8",
        newline="",
        buffering=1024 * 1024
    ) as file:

        # Manually write column headers
        header = ",".join(
            escape_csv_field(col)
            for col in columns
        )

        file.write(header + "\n")

        # Write data row by row
        for row in data.itertuples(
            index=False,
            name=None
        ):

            formatted_row = []

            for value in row:

                formatted_value = escape_csv_field(value)

                formatted_row.append(formatted_value)

            # Join values using comma
            csv_line = ",".join(formatted_row)

            file.write(csv_line + "\n")

            total_rows += 1

    return total_rows


# ==========================================
# STEP 7: SAVE DATA WITHOUT to_csv()
# ==========================================

print("\nWriting processed dataset manually...")

total_rows = manual_csv_writer(
    df,
    output_file
)

print("\nDataset saved successfully!")

print("Output File:", output_file)

print("Total Rows Written:", total_rows)


# ==========================================
# STEP 8: VERIFY GENERATED CSV
# ==========================================

# Read the saved file again
# This is only for verification.

verified_df = pd.read_csv(output_file)

print("\nVerified Dataset:")
print(verified_df.head())

print("\nVerified Dataset Shape:")
print(verified_df.shape)


# ==========================================
# STEP 9: CHECK DATA INTEGRITY
# ==========================================

print("\nChecking Dataset Integrity...")

if verified_df.shape == df.shape:

    print("SUCCESS: Row and column counts match!")

else:

    print("WARNING: Dataset dimensions do not match!")


# ==========================================
# STEP 10: COMPARE FILE STORAGE SIZE
# ==========================================

original_size = os.path.getsize(input_file)

new_size = os.path.getsize(output_file)

print("\nFile Storage Information:")

print(
    "Original File Size:",
    round(original_size / 1024, 2),
    "KB"
)

print(
    "New File Size:",
    round(new_size / 1024, 2),
    "KB"
)

if original_size > 0:

    reduction = (
        (original_size - new_size)
        / original_size
    ) * 100

    print(
        "Storage Size Change:",
        round(reduction, 2),
        "%"
    )


# ==========================================
# STEP 11: CREATE COMPRESSED CSV FILE
# ==========================================

compressed_file = "processed_heart.csv.gz"

with open(output_file, "rb") as source:

    with gzip.open(
        compressed_file,
        "wb",
        compresslevel=9
    ) as destination:

        # Copy file contents in chunks
        while True:

            chunk = source.read(1024 * 1024)

            if not chunk:
                break

            destination.write(chunk)


compressed_size = os.path.getsize(compressed_file)

print("\nCompressed CSV Created!")

print(
    "Compressed File Size:",
    round(compressed_size / 1024, 2),
    "KB"
)


# ==========================================
# STEP 12: FINAL RESULT
# ==========================================

print("\n================================")

print("MANUAL CSV WRITING COMPLETED")

print("================================")

print("Input File:", input_file)

print("Output File:", output_file)

print("Compressed File:", compressed_file)

print("Rows Written:", total_rows)

print("Columns:", len(df.columns))

print("\nAll Steps Completed Successfully!")
