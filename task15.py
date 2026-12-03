
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("heart.csv")

print("Original Dataset:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# Check required columns
required_columns = ["chol", "thalach"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in dataset!")


# ==========================================
# STEP 2: CONVERT COLUMNS INTO NUMBERS
# ==========================================

df["chol"] = pd.to_numeric(df["chol"], errors="coerce")

df["thalach"] = pd.to_numeric(df["thalach"], errors="coerce")

# Replace infinite values with missing values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Fill missing values using manually calculated median
def manual_median(series):

    values = sorted(series.dropna().tolist())

    if len(values) == 0:
        return 0

    n = len(values)

    if n % 2 == 1:
        return values[n // 2]

    return (values[n // 2 - 1] + values[n // 2]) / 2


chol_median = manual_median(df["chol"])

thalach_median = manual_median(df["thalach"])

df["chol"] = df["chol"].fillna(chol_median)

df["thalach"] = df["thalach"].fillna(thalach_median)


# ==========================================
# STEP 3: MANUAL PERCENTILE CALCULATION
# ==========================================

def manual_percentile(values, percentile):

    sorted_values = sorted(values)

    n = len(sorted_values)

    if n == 0:
        return 0

    if n == 1:
        return sorted_values[0]

    position = (percentile / 100) * (n - 1)

    lower_index = int(position)

    upper_index = min(lower_index + 1, n - 1)

    fraction = position - lower_index

    result = (
        sorted_values[lower_index] * (1 - fraction)
        + sorted_values[upper_index] * fraction
    )

    return result


# ==========================================
# STEP 4: CUSTOM FEATURE ENGINEERING CLASS
# ==========================================

class HeartRiskFeature:

    def __init__(self):

        self.chol_reference = []
        self.thalach_reference = []

        self.chol_low = 0
        self.chol_high = 0

        self.thalach_low = 0
        self.thalach_high = 0

        self.chol_median = 0
        self.thalach_median = 0

    # --------------------------------------
    # FIT: LEARN TRAINING DATA INFORMATION
    # --------------------------------------

    def fit(self, data):

        chol = data["chol"].dropna().tolist()

        thalach = data["thalach"].dropna().tolist()

        if not chol or not thalach:
            raise ValueError("Training data must contain valid values.")

        self.chol_median = manual_median(data["chol"])

        self.thalach_median = manual_median(data["thalach"])

        self.chol_low = manual_percentile(chol, 5)

        self.chol_high = manual_percentile(chol, 95)

        self.thalach_low = manual_percentile(thalach, 5)

        self.thalach_high = manual_percentile(thalach, 95)

        self.chol_reference = [
            min(max(x, self.chol_low), self.chol_high)
            for x in chol
        ]

        self.thalach_reference = [
            min(max(x, self.thalach_low), self.thalach_high)
            for x in thalach
        ]

        return self

    # --------------------------------------
    # CALCULATE PERCENTILE RANK
    # --------------------------------------

    def percentile_rank(self, value, reference):

        count_less = 0
        count_equal = 0

        for item in reference:

            if item < value:
                count_less += 1

            elif item == value:
                count_equal += 1

        rank = (
            count_less + (0.5 * count_equal)
        ) / len(reference)

        return rank

    # --------------------------------------
    # TRANSFORM: CREATE NEW FEATURE
    # --------------------------------------

    def transform(self, data):

        result = data.copy()

        chol_values = result["chol"].fillna(
            self.chol_median
        ).tolist()

        thalach_values = result["thalach"].fillna(
            self.thalach_median
        ).tolist()

        risk_scores = []

        chol_percentiles = []

        thalach_percentiles = []

        interaction_scores = []

        for chol, thalach in zip(
            chol_values, thalach_values
        ):

            # 1. Handle extreme values
            chol = min(
                max(chol, self.chol_low),
                self.chol_high
            )

            thalach = min(
                max(thalach, self.thalach_low),
                self.thalach_high
            )

            # 2. Calculate percentile ranks
            chol_rank = self.percentile_rank(
                chol,
                self.chol_reference
            )

            thalach_rank = self.percentile_rank(
                thalach,
                self.thalach_reference
            )

            # 3. Higher cholesterol percentile
            cholesterol_risk = chol_rank

            # 4. Lower maximum heart rate percentile
            heart_rate_risk = 1 - thalach_rank

            # 5. Interaction term
            interaction = (
                cholesterol_risk * heart_rate_risk
            )

            # 6. Combined weighted risk feature
            risk_factor = (
                0.35 * cholesterol_risk
                + 0.35 * heart_rate_risk
                + 0.30 * interaction
            )

            # Convert into 0 to 100 score
            risk_factor = risk_factor * 100

            risk_scores.append(risk_factor)

            chol_percentiles.append(
                cholesterol_risk * 100
            )

            thalach_percentiles.append(
                thalach_rank * 100
            )

            interaction_scores.append(interaction)

        # Add new columns
        result["chol_percentile"] = chol_percentiles

        result["thalach_percentile"] = thalach_percentiles

        result["interaction_score"] = interaction_scores

        result["risk_factor"] = risk_scores

        return result


# ==========================================
# STEP 5: CREATE AND APPLY FEATURE
# ==========================================

feature_creator = HeartRiskFeature()

# Learn from current dataset
feature_creator.fit(df)

# Create new features
df_new = feature_creator.transform(df)

print("\nNew Feature Dataset:")
print(df_new.head(10))


# ==========================================
# STEP 6: DISPLAY RISK FACTOR
# ==========================================

print("\nRisk Factor Values:")

print(df_new[
    [
        "chol",
        "thalach",
        "chol_percentile",
        "thalach_percentile",
        "interaction_score",
        "risk_factor"
    ]
].head(10))


# ==========================================
# STEP 7: RISK FACTOR SUMMARY
# ==========================================

print("\nRisk Factor Statistics:")

print(df_new["risk_factor"].describe())


# ==========================================
# STEP 8: VISUALIZE RISK FACTOR
# ==========================================

plt.figure(figsize=(10, 5))

plt.hist(
    df_new["risk_factor"],
    bins=20,
    edgecolor="black"
)

plt.title("Distribution of Engineered Risk Factor")

plt.xlabel("Risk Factor Score")

plt.ylabel("Number of Patients")

plt.grid(axis="y", alpha=0.3)

plt.show()


# ==========================================
# STEP 9: CHOLESTEROL VS THALACH
# ==========================================

plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    df_new["chol"],
    df_new["thalach"],
    c=df_new["risk_factor"],
    cmap="coolwarm",
    alpha=0.7
)

plt.colorbar(
    scatter,
    label="Experimental Risk Factor"
)

plt.title("Cholesterol vs Maximum Heart Rate")

plt.xlabel("Cholesterol (chol)")

plt.ylabel("Maximum Heart Rate (thalach)")

plt.grid(alpha=0.3)

plt.show()


# ==========================================
# STEP 10: SAVE FINAL DATASET
# ==========================================

df_new.to_csv(
    "heart_with_risk.csv",
    index=False
)

print("\nNew dataset saved successfully!")

print("\nOriginal Dataset Shape:", df.shape)

print("New Dataset Shape:", df_new.shape)

print("\nFeature Engineering Completed Successfully!")
