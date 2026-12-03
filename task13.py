
# ============================================================
# HEART DISEASE PREDICTION
# MANUAL NORMALIZATION AND STANDARDIZATION
# NO BUILT-IN SCALING FUNCTIONS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# TASK 1: LOAD DATASET
# ============================================================

df = pd.read_csv("heart.csv")

print("=" * 60)
print("HEART DISEASE DATASET")
print("=" * 60)

print("Dataset Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

# ============================================================
# TASK 2: IDENTIFY TARGET AND NUMERICAL FEATURES
# ============================================================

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

if target_column is None:
    target_column = df.columns[-1]

print("\nTarget Column:", target_column)

# These columns are categorical even if stored as numbers
categorical_names = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal",
    "chestpain", "chest_pain",
    "thalassemia"
]

# Identify numerical columns
all_numeric_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

# Exclude target and encoded categorical columns
numerical_features = []

for col in all_numeric_columns:

    if col == target_column:
        continue

    if col.lower() in categorical_names:
        continue

    numerical_features.append(col)

print("\nNumerical features selected:")
print(numerical_features)

if len(numerical_features) == 0:
    raise ValueError(
        "No continuous numerical features found. "
        "Check your dataset column names."
    )

# ============================================================
# TASK 3: MANUAL MATHEMATICAL FUNCTIONS
# ============================================================

# MANUAL MEAN
def manual_mean(values):

    values = [float(x) for x in values if not pd.isna(x)]

    if len(values) == 0:
        return 0

    total = 0

    for value in values:
        total += value

    return total / len(values)


# MANUAL MEDIAN
def manual_median(values):

    values = sorted(
        [float(x) for x in values if not pd.isna(x)]
    )

    n = len(values)

    if n == 0:
        return 0

    middle = n // 2

    if n % 2 == 0:
        return (values[middle - 1] + values[middle]) / 2

    return values[middle]


# MANUAL STANDARD DEVIATION
def manual_std(values):

    values = [float(x) for x in values if not pd.isna(x)]

    n = len(values)

    if n <= 1:
        return 0

    mean_value = manual_mean(values)

    squared_sum = 0

    for value in values:
        squared_sum += (value - mean_value) ** 2

    return (squared_sum / (n - 1)) ** 0.5


# MANUAL PERCENTILE
def manual_percentile(values, percentage):

    values = sorted(
        [float(x) for x in values if not pd.isna(x)]
    )

    n = len(values)

    if n == 0:
        return 0

    position = (n - 1) * percentage / 100

    lower = int(position)
    upper = min(lower + 1, n - 1)

    fraction = position - lower

    return (
        values[lower] * (1 - fraction)
        + values[upper] * fraction
    )


# MANUAL SKEWNESS
def manual_skewness(values):

    values = [float(x) for x in values if not pd.isna(x)]

    n = len(values)

    if n < 3:
        return 0

    mean_value = manual_mean(values)

    std_value = manual_std(values)

    if std_value == 0:
        return 0

    total = 0

    for value in values:
        total += ((value - mean_value) / std_value) ** 3

    return (n / ((n - 1) * (n - 2))) * total


# ============================================================
# TASK 4: FILL MISSING VALUES MANUALLY
# ==============================================================

working_df = df.copy()

for col in numerical_features:

    median_value = manual_median(
        working_df[col].tolist()
    )

    working_df[col] = working_df[col].fillna(
        median_value
    )

print("\nMissing numerical values handled using median.")


# ============================================================
# TASK 5: OUTLIER DETECTION USING IQR
# ==============================================================

outlier_report = {}

for col in numerical_features:

    values = working_df[col].tolist()

    q1 = manual_percentile(values, 25)

    q3 = manual_percentile(values, 75)

    iqr = q3 - q1

    lower_limit = q1 - (1.5 * iqr)

    upper_limit = q3 + (1.5 * iqr)

    outlier_count = 0

    for value in values:

        if value < lower_limit or value > upper_limit:
            outlier_count += 1

    outlier_report[col] = {
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower Limit": lower_limit,
        "Upper Limit": upper_limit,
        "Outliers": outlier_count
    }

print("\n" + "=" * 60)
print("OUTLIER DETECTION REPORT")
print("=" * 60)

for col, result in outlier_report.items():

    print("\nFeature:", col)

    for key, value in result.items():

        print(key, ":", round(value, 3))


# ============================================================
# TASK 6: HANDLE OUTLIERS USING MANUAL CLIPPING
# ==============================================================

clipped_df = working_df.copy()

for col in numerical_features:

    values = working_df[col].tolist()

    # Calculate 1st and 99th percentile
    lower_limit = manual_percentile(values, 1)

    upper_limit = manual_percentile(values, 99)

    new_values = []

    for value in values:

        if value < lower_limit:
            value = lower_limit

        elif value > upper_limit:
            value = upper_limit

        new_values.append(value)

    clipped_df[col] = new_values

print("\nOutlier clipping completed using 1st and 99th percentiles.")


# ============================================================
# TASK 7: HANDLE SKEWED DISTRIBUTIONS
# ==============================================================

skewed_df = clipped_df.copy()

skew_report = {}

for col in numerical_features:

    values = clipped_df[col].tolist()

    skew_value = manual_skewness(values)

    skew_report[col] = skew_value

    # Apply log transformation only when values are non-negative
    if skew_value > 1 and min(values) >= 0:

        transformed_values = []

        for value in values:

            transformed_values.append(
                np.log1p(value)
            )

        skewed_df[col] = transformed_values

        print(
            col,
            "is highly right-skewed. Log transformation applied."
        )

    else:

        print(
            col,
            "does not require log transformation."
        )

print("\nSkewness analysis completed.")


# ============================================================
# TASK 8: MANUAL MIN-MAX NORMALIZATION
# ==============================================================

normalized_df = clipped_df.copy()

for col in numerical_features:

    values = clipped_df[col].tolist()

    minimum = min(values)

    maximum = max(values)

    new_values = []

    for value in values:

        if maximum == minimum:
            scaled_value = 0

        else:
            scaled_value = (
                (value - minimum) / (maximum - minimum)
            )

        new_values.append(scaled_value)

    normalized_df[col] = new_values

print("\nManual Min-Max Normalization completed.")

normalized_df.to_csv(
    "normalized_heart.csv",
    index=False
)


# ============================================================
# TASK 9: MANUAL Z-SCORE STANDARDIZATION
# ==============================================================

standardized_df = clipped_df.copy()

for col in numerical_features:

    values = clipped_df[col].tolist()

    mean_value = manual_mean(values)

    std_value = manual_std(values)

    new_values = []

    for value in values:

        if std_value == 0:
            scaled_value = 0

        else:
            scaled_value = (
                (value - mean_value) / std_value
            )

        new_values.append(scaled_value)

    standardized_df[col] = new_values

print("\nManual Z-score Standardization completed.")

standardized_df.to_csv(
    "standardized_heart.csv",
    index=False
)


# ============================================================
# TASK 10: MANUAL ROBUST SCALING
# ==============================================================

robust_df = skewed_df.copy()

for col in numerical_features:

    values = skewed_df[col].tolist()

    median_value = manual_median(values)

    q1 = manual_percentile(values, 25)

    q3 = manual_percentile(values, 75)

    iqr = q3 - q1

    new_values = []

    for value in values:

        if iqr == 0:
            scaled_value = 0

        else:
            scaled_value = (
                (value - median_value) / iqr
            )

        new_values.append(scaled_value)

    robust_df[col] = new_values

print("\nManual Robust Scaling completed.")

robust_df.to_csv(
    "robust_scaled_heart.csv",
    index=False
)


# ============================================================
# TASK 11: DISPLAY STATISTICAL COMPARISON
# ==============================================================

print("\n" + "=" * 60)
print("SCALING COMPARISON")
print("=" * 60)

for col in numerical_features:

    print("\nFEATURE:", col)

    print("Original Mean:",
          round(manual_mean(working_df[col]), 3))

    print("Original Median:",
          round(manual_median(working_df[col]), 3))

    print("Original Std:",
          round(manual_std(working_df[col]), 3))

    print("Normalized Minimum:",
          round(min(normalized_df[col]), 3))

    print("Normalized Maximum:",
          round(max(normalized_df[col]), 3))

    print("Standardized Mean:",
          round(manual_mean(standardized_df[col]), 3))

    print("Robust Median:",
          round(manual_median(robust_df[col]), 3))


# ============================================================
# TASK 12: VISUALIZE ORIGINAL AND SCALED DATA
# ==============================================================

selected_column = numerical_features[0]

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

fig.patch.set_facecolor("#F4F7FA")

datasets = [
    (working_df, "Original Data", "#3498DB"),
    (normalized_df, "Min-Max Normalization", "#2ECC71"),
    (standardized_df, "Z-score Standardization", "#E67E22"),
    (robust_df, "Robust Scaling", "#9B59B6")
]

for ax, (data, title, color) in zip(
    axes.flatten(), datasets
):

    ax.set_facecolor("white")

    ax.hist(
        data[selected_column],
        bins=20,
        color=color,
        edgecolor="black",
        alpha=0.8
    )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel(selected_column)

    ax.set_ylabel("Frequency")

    ax.grid(
        linestyle="--",
        alpha=0.3
    )

plt.suptitle(
    f"Scaling Comparison: {selected_column}",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "scaling_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# TASK 13: COMPARE ALL NUMERICAL FEATURES
# ==============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 6)
)

fig.patch.set_facecolor("#F4F7FA")

scaling_datasets = [
    (normalized_df, "Min-Max Normalization"),
    (standardized_df, "Z-score Standardization"),
    (robust_df, "Robust Scaling")
]

for ax, (data, title) in zip(
    axes, scaling_datasets
):

    ax.boxplot(
        [data[col].tolist() for col in numerical_features],
        patch_artist=True,
        showmeans=True
    )

    ax.set_xticks(
        range(1, len(numerical_features) + 1)
    )

    ax.set_xticklabels(
        numerical_features,
        rotation=45,
        ha="right"
    )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    ax.set_ylabel("Scaled Values")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

plt.tight_layout()

plt.savefig(
    "all_scaling_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# TASK 14: FINAL RESULT
# ==============================================================

print("\n" + "=" * 60)

print("MANUAL SCALING COMPLETED SUCCESSFULLY!")

print("=" * 60)

print("Numerical features:", numerical_features)

print("\nGenerated files:")

print("1. normalized_heart.csv")

print("2. standardized_heart.csv")

print("3. robust_scaled_heart.csv")

print("4. scaling_comparison.png")

print("5. all_scaling_comparison.png")

print("\nAll scaling tasks completed!")
