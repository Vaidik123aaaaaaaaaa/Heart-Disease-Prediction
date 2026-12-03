
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("heart.csv")

print("\nORIGINAL DATASET")
print(df.head())

print("\nDATASET SHAPE:", df.shape)
print("\nCOLUMN NAMES:")
print(df.columns.tolist())


# ==========================================
# 2. IDENTIFY NUMERICAL FEATURES
# ==========================================

# Common continuous numerical features
possible_features = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

numerical_columns = [
    col for col in possible_features if col in df.columns
]

if not numerical_columns:
    raise ValueError(
        "No expected numerical features found. "
        "Check your CSV column names."
    )

print("\nNUMERICAL FEATURES:")
print(numerical_columns)


# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

for col in numerical_columns:

    values = []

    for value in df[col]:

        try:
            number = float(value)

            if np.isfinite(number):
                values.append(number)
            else:
                values.append(np.nan)

        except (ValueError, TypeError):
            values.append(np.nan)

    df[col] = values

    # Calculate median manually
    valid_values = sorted(
        [x for x in values if not pd.isna(x)]
    )

    if len(valid_values) == 0:
        raise ValueError(
            f"Column {col} has no valid numerical values."
        )

    n = len(valid_values)

    if n % 2 == 1:
        median = valid_values[n // 2]
    else:
        median = (
            valid_values[n // 2 - 1] +
            valid_values[n // 2]
        ) / 2

    df[col] = df[col].fillna(median)

print("\nMissing values handled successfully!")


# ==========================================
# 4. MANUAL PERCENTILE FUNCTION
# ==========================================

def manual_percentile(data, percentage):

    sorted_data = sorted(data)

    n = len(sorted_data)

    position = (n - 1) * percentage / 100

    lower_index = int(position)
    upper_index = min(lower_index + 1, n - 1)

    fraction = position - lower_index

    result = (
        sorted_data[lower_index] * (1 - fraction)
        + sorted_data[upper_index] * fraction
    )

    return result


# ==========================================
# 5. HANDLE OUTLIERS USING IQR
# ==========================================

outlier_data = {}

for col in numerical_columns:

    values = df[col].tolist()

    q1 = manual_percentile(values, 25)
    q3 = manual_percentile(values, 75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    outlier_count = 0

    capped_values = []

    for value in values:

        if value < lower_limit:
            capped_values.append(lower_limit)
            outlier_count += 1

        elif value > upper_limit:
            capped_values.append(upper_limit)
            outlier_count += 1

        else:
            capped_values.append(value)

    df[col] = capped_values

    outlier_data[col] = {
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower Limit": lower_limit,
        "Upper Limit": upper_limit,
        "Outliers Capped": outlier_count
    }

print("\nOUTLIER HANDLING RESULTS")

for col, details in outlier_data.items():

    print("\nColumn:", col)

    for name, value in details.items():
        print(name, ":", round(value, 3))


# ==========================================
# 6. MANUAL SKEWNESS CALCULATION
# ==========================================

def calculate_skewness(data):

    n = len(data)

    mean = sum(data) / n

    variance = sum(
        (x - mean) ** 2 for x in data
    ) / n

    std = variance ** 0.5

    if std == 0:
        return 0

    third_moment = sum(
        (x - mean) ** 3 for x in data
    ) / n

    skewness = third_moment / (std ** 3)

    return skewness


# ==========================================
# 7. HANDLE SKEWED DISTRIBUTIONS
# ==========================================

skew_results = {}

for col in numerical_columns:

    values = df[col].tolist()

    skew_value = calculate_skewness(values)

    skew_results[col] = skew_value

    print(
        f"\n{col} Skewness:",
        round(skew_value, 3)
    )

    # Apply log transformation only for
    # highly positively skewed non-negative data

    if skew_value > 1 and min(values) >= 0:

        df[col] = [
            np.log1p(value) for value in values
        ]

        print(
            col,
            "Log transformation applied."
        )

    else:

        print(
            col,
            "Log transformation not required."
        )


# ==========================================
# 8. SAVE PREPARED NUMERICAL DATA
# ==========================================

prepared_df = df.copy()


# ==========================================
# 9. MANUAL MIN-MAX NORMALIZATION
# ==========================================

minmax_df = prepared_df.copy()

for col in numerical_columns:

    values = prepared_df[col].tolist()

    minimum = min(values)
    maximum = max(values)

    if maximum == minimum:
        scaled_values = [0.0] * len(values)

    else:

        scaled_values = [
            (x - minimum) / (maximum - minimum)
            for x in values
        ]

    minmax_df[col] = scaled_values

minmax_df.to_csv(
    "heart_minmax.csv",
    index=False
)

print("\nMIN-MAX NORMALIZATION COMPLETED!")


# ==========================================
# 10. MANUAL STANDARDIZATION
# ==========================================

standard_df = prepared_df.copy()

for col in numerical_columns:

    values = prepared_df[col].tolist()

    mean = sum(values) / len(values)

    variance = sum(
        (x - mean) ** 2 for x in values
    ) / len(values)

    std = variance ** 0.5

    if std == 0:
        scaled_values = [0.0] * len(values)

    else:

        scaled_values = [
            (x - mean) / std
            for x in values
        ]

    standard_df[col] = scaled_values

standard_df.to_csv(
    "heart_standardized.csv",
    index=False
)

print("\nSTANDARDIZATION COMPLETED!")


# ==========================================
# 11. MANUAL ROBUST SCALING
# ==========================================

robust_df = prepared_df.copy()

for col in numerical_columns:

    values = prepared_df[col].tolist()

    q1 = manual_percentile(values, 25)
    q3 = manual_percentile(values, 75)

    iqr = q3 - q1

    median = manual_percentile(values, 50)

    if iqr == 0:
        scaled_values = [0.0] * len(values)

    else:

        scaled_values = [
            (x - median) / iqr
            for x in values
        ]

    robust_df[col] = scaled_values

robust_df.to_csv(
    "heart_robust.csv",
    index=False
)

print("\nROBUST SCALING COMPLETED!")


# ==========================================
# 12. DISPLAY COMPARISON
# ==========================================

print("\nORIGINAL DATA:")
print(pd.read_csv("heart.csv")[numerical_columns].head())

print("\nMIN-MAX NORMALIZED DATA:")
print(minmax_df[numerical_columns].head())

print("\nSTANDARDIZED DATA:")
print(standard_df[numerical_columns].head())

print("\nROBUST SCALED DATA:")
print(robust_df[numerical_columns].head())


# ==========================================
# 13. VISUALIZE SCALING RESULTS
# ==========================================

for col in numerical_columns:

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.hist(
        prepared_df[col],
        bins=20,
        edgecolor="black"
    )
    plt.title("Prepared: " + col)

    plt.subplot(1, 3, 2)
    plt.hist(
        minmax_df[col],
        bins=20,
        edgecolor="black"
    )
    plt.title("Min-Max: " + col)

    plt.subplot(1, 3, 3)
    plt.hist(
        robust_df[col],
        bins=20,
        edgecolor="black"
    )
    plt.title("Robust: " + col)

    plt.tight_layout()
    plt.show()


# ==========================================
# 14. FINAL RESULT
# ==========================================

print("\n================================")
print("ALL SCALING TASKS COMPLETED!")
print("================================")

print("\nGenerated Files:")

print("1. heart_minmax.csv")
print("2. heart_standardized.csv")
print("3. heart_robust.csv")

print("\nSelected Numerical Columns:")
print(numerical_columns)
