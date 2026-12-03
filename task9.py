
import pandas as pd
import numpy as np




df = pd.read_csv("heart.csv")

print("\nORIGINAL DATASET")
print(df.head())

print("\nDATASET SHAPE:", df.shape)
print("\nAVAILABLE COLUMNS:")
print(df.columns.tolist())




required_columns = ["chol", "thalach", "age"]

for col in required_columns:

    if col not in df.columns:
        raise ValueError(
            f"Required column '{col}' not found in dataset!"
        )

print("\nAll required columns are available!")





for col in required_columns:

    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

    median_value = df[col].median()

    if pd.isna(median_value):
        raise ValueError(
            f"Column {col} contains no valid numerical values."
        )

    df[col] = df[col].fillna(median_value)

print("\nMissing values handled!")




df["chol_score"] = (
    df["chol"] - 200
) / 40

print("\nCHOLESTEROL SCORE:")
print(df[["chol", "chol_score"]].head())


# ==========================================
# 5. HEART RATE SCORE
# ==========================================

# Age-based reference heart rate
# This is an exploratory formula only.

df["expected_hr"] = 220 - df["age"]

df["heart_rate_score"] = (
    df["expected_hr"] - df["thalach"]
) / 30

print("\nHEART RATE SCORE:")
print(
    df[
        ["age", "thalach", "heart_rate_score"]
    ].head()
)


# ==========================================
# 6. INTERACTION TERM
# ==========================================

df["interaction_score"] = (
    df["chol_score"] *
    df["heart_rate_score"]
)

print("\nINTERACTION SCORE:")
print(df[["interaction_score"]].head())


# ==========================================
# 7. MANUAL PERCENTILE RANK FUNCTION
# ==========================================

def manual_percentile_rank(series):

    values = series.tolist()

    n = len(values)

    sorted_values = sorted(values)

    percentile_values = []

    for value in values:

        less_count = 0
        equal_count = 0

        for other_value in sorted_values:

            if other_value < value:
                less_count += 1

            elif other_value == value:
                equal_count += 1

        # Average rank for tied values
        rank = less_count + (equal_count + 1) / 2

        if n == 1:
            percentile = 50

        else:
            percentile = (
                (rank - 1) / (n - 1)
            ) * 100

        percentile_values.append(percentile)

    return percentile_values


# ==========================================
# 8. CALCULATE PERCENTILE RANKING
# ==========================================

df["chol_percentile"] = manual_percentile_rank(
    df["chol"]
)

df["thalach_percentile"] = manual_percentile_rank(
    df["thalach"]
)

print("\nPERCENTILE RANKING:")
print(
    df[
        [
            "chol",
            "chol_percentile",
            "thalach",
            "thalach_percentile"
        ]
    ].head()
)


# ==========================================
# 9. COMBINED PERCENTILE SCORE
# ==========================================

df["percentile_score"] = (

    df["chol_percentile"] +

    (100 - df["thalach_percentile"])

) / 200

print("\nCOMBINED PERCENTILE SCORE:")
print(df[["percentile_score"]].head())


# ==========================================
# 10. CREATE FINAL RISK FACTOR
# ==========================================

df["risk_factor"] = (

    0.35 * df["chol_score"] +

    0.25 * df["heart_rate_score"] +

    0.15 * df["interaction_score"] +

    0.25 * df["percentile_score"]

)

print("\nNEW RISK FACTOR CREATED!")
print(df[["risk_factor"]].head())


# ==========================================
# 11. CREATE RISK CATEGORIES
# ==========================================

# Divide the feature distribution into
# three percentile-based groups.

low_limit = df["risk_factor"].quantile(0.33)

high_limit = df["risk_factor"].quantile(0.67)


def classify_risk(value):

    if value <= low_limit:
        return "Low"

    elif value <= high_limit:
        return "Medium"

    else:
        return "High"


df["risk_category"] = [
    classify_risk(value)
    for value in df["risk_factor"]
]


print("\nRISK CATEGORY:")
print(
    df[
        ["risk_factor", "risk_category"]
    ].head(10)
)


# ==========================================
# 12. DISPLAY FINAL DATASET
# ==========================================

print("\nFINAL DATASET:")
print(df.head(10))

print("\nRISK CATEGORY COUNTS:")
print(df["risk_category"].value_counts())


# ==========================================
# 13. SAVE FINAL DATASET
# ==========================================

df.to_csv(
    "heart_with_risk_factor.csv",
    index=False
)

print("\n====================================")
print("FEATURE ENGINEERING COMPLETED!")
print("====================================")

print("New Feature: risk_factor")
print("New Category: risk_category")

print("Saved File: heart_with_risk_factor.csv")
