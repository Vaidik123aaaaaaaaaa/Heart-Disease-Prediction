
import pandas as pd
import matplotlib.pyplot as plt
import math
import os

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

file_path = "heart.csv"

df = pd.read_csv(file_path)

print("\n========== DATASET ==========")
print(df.head())

print("\nDataset Shape:", df.shape)

# Create output folder
os.makedirs("output", exist_ok=True)


# ==========================================
# STEP 2: SELECT NUMERICAL COLUMNS
# ==========================================

numeric_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Exclude target columns from feature outlier analysis
target_names = ["target", "heartdisease", "heart_disease", "output"]

numeric_columns = [
    col for col in numeric_columns
    if col.lower() not in target_names
]

print("\nNumerical Columns:")
print(numeric_columns)


# ==========================================
# STEP 3: MANUAL PERCENTILE FUNCTION
# ==========================================

def manual_percentile(data, percentage):

    sorted_data = sorted(data)

    n = len(sorted_data)

    if n == 0:
        return None

    position = (n - 1) * percentage

    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    if lower_index == upper_index:
        return sorted_data[lower_index]

    lower_value = sorted_data[lower_index]
    upper_value = sorted_data[upper_index]

    fraction = position - lower_index

    result = (
        lower_value +
        fraction * (upper_value - lower_value)
    )

    return result


# ==========================================
# STEP 4: MANUAL OUTLIER CALCULATION
# ==========================================

results = {}

for column in numeric_columns:

    data = df[column].dropna().tolist()

    if len(data) < 2:
        print("Skipping:", column)
        continue

    # Calculate quartiles manually
    Q1 = manual_percentile(data, 0.25)
    Q2 = manual_percentile(data, 0.50)
    Q3 = manual_percentile(data, 0.75)

    # Calculate IQR
    IQR = Q3 - Q1

    # Calculate fences
    lower_fence = Q1 - (1.5 * IQR)
    upper_fence = Q3 + (1.5 * IQR)

    # Find actual whisker endpoints
    sorted_data = sorted(data)

    lower_whisker = min(
        x for x in sorted_data if x >= lower_fence
    )

    upper_whisker = max(
        x for x in sorted_data if x <= upper_fence
    )

    # Identify outliers
    outliers = [
        x for x in data
        if x < lower_fence or x > upper_fence
    ]

    results[column] = {
        "data": data,
        "Q1": Q1,
        "Q2": Q2,
        "Q3": Q3,
        "IQR": IQR,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "lower_whisker": lower_whisker,
        "upper_whisker": upper_whisker,
        "outliers": outliers
    }


# ==========================================
# STEP 5: DISPLAY CALCULATIONS
# ==========================================

print("\n========== OUTLIER ANALYSIS ==========")

report = []

for column, values in results.items():

    print("\nFeature:", column)
    print("Q1:", round(values["Q1"], 2))
    print("Median (Q2):", round(values["Q2"], 2))
    print("Q3:", round(values["Q3"], 2))
    print("IQR:", round(values["IQR"], 2))

    print("Lower Fence:",
          round(values["lower_fence"], 2))

    print("Upper Fence:",
          round(values["upper_fence"], 2))

    print("Outlier Count:",
          len(values["outliers"]))

    print("Outliers:", values["outliers"])

    report.append({
        "Feature": column,
        "Q1": values["Q1"],
        "Median": values["Q2"],
        "Q3": values["Q3"],
        "IQR": values["IQR"],
        "Lower Fence": values["lower_fence"],
        "Upper Fence": values["upper_fence"],
        "Outlier Count": len(values["outliers"])
    })


# ==========================================
# STEP 6: CREATE MANUAL BOXPLOTS
# RAW MATPLOTLIB DRAWING FUNCTIONS
# ==========================================

total_features = len(results)

if total_features == 0:
    raise ValueError("No suitable numerical columns found.")

columns_per_row = 2
rows = math.ceil(total_features / columns_per_row)

fig, axes = plt.subplots(
    rows,
    columns_per_row,
    figsize=(14, 4 * rows),
    squeeze=False
)

axes = axes.flatten()

for index, (column, values) in enumerate(results.items()):

    ax = axes[index]

    Q1 = values["Q1"]
    Q2 = values["Q2"]
    Q3 = values["Q3"]

    lower_whisker = values["lower_whisker"]
    upper_whisker = values["upper_whisker"]

    outliers = values["outliers"]

    # Draw box
    ax.fill_between(
        [0.7, 1.3],
        Q1,
        Q3,
        alpha=0.4
    )

    # Draw box boundaries
    ax.plot(
        [0.7, 1.3, 1.3, 0.7, 0.7],
        [Q1, Q1, Q3, Q3, Q1],
        linewidth=2
    )

    # Draw median line
    ax.plot(
        [0.7, 1.3],
        [Q2, Q2],
        linewidth=3
    )

    # Draw lower whisker
    ax.plot(
        [1, 1],
        [lower_whisker, Q1],
        linewidth=2
    )

    # Draw upper whisker
    ax.plot(
        [1, 1],
        [Q3, upper_whisker],
        linewidth=2
    )

    # Draw whisker caps
    ax.plot(
        [0.85, 1.15],
        [lower_whisker, lower_whisker],
        linewidth=2
    )

    ax.plot(
        [0.85, 1.15],
        [upper_whisker, upper_whisker],
        linewidth=2
    )

    # Draw outliers
    if len(outliers) > 0:

        ax.scatter(
            [1] * len(outliers),
            outliers,
            marker="o",
            s=45,
            label="Outliers"
        )

    # Display fence values
    ax.axhline(
        values["lower_fence"],
        linestyle="--",
        linewidth=1,
        label="Lower Fence"
    )

    ax.axhline(
        values["upper_fence"],
        linestyle=":",
        linewidth=1,
        label="Upper Fence"
    )

    ax.set_title(
        "Box Plot - " + column
    )

    ax.set_ylabel("Values")

    ax.set_xticks([1])
    ax.set_xticklabels([column])

    ax.grid(True, alpha=0.3)

    ax.legend(fontsize=8)


# Hide unused subplots
for index in range(total_features, len(axes)):
    axes[index].set_visible(False)


# ==========================================
# STEP 7: SAVE BOX PLOT
# ==========================================

plt.tight_layout()

plt.savefig(
    "output/heart_disease_boxplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# STEP 8: SAVE OUTLIER REPORT
# ==========================================

report_df = pd.DataFrame(report)

report_df.to_csv(
    "output/outlier_report.csv",
    index=False
)

print("\n========== COMPLETED ==========")

print("Box plots saved successfully!")
print("Outlier report saved successfully!")

print("\nOutput Folder: output/")
