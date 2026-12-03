


import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



os.makedirs("outputs", exist_ok=True)



df = pd.read_csv("heart.csv")

print("\n========== DATASET ==========")
print(df.head())

print("\nDataset Shape:", df.shape)



numeric_columns = []

for column in df.columns:

    if pd.api.types.is_numeric_dtype(df[column]):
        numeric_columns.append(column)

print("\nNumerical Columns:")
print(numeric_columns)

if len(numeric_columns) == 0:
    print("No numerical columns found!")
    exit()

# ==========================================================
# STEP 4: CLEAN NUMERICAL VALUES FOR VISUALIZATION
# ==========================================================

# Convert numeric columns to numeric values
# and replace invalid values with NaN.

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove missing values only for plotting each column.
# This is visualization preprocessing, not dataset deletion.

# ==========================================================
# STEP 5: CUSTOM COLOR PALETTE
# ==========================================================

colors = [
    "#3498DB",
    "#E67E22",
    "#2ECC71",
    "#E74C3C",
    "#9B59B6",
    "#1ABC9C",
    "#F1C40F",
    "#34495E",
    "#FF69B4",
    "#16A085",
    "#D35400",
    "#8E44AD",
    "#7F8C8D",
    "#C0392B"
]

# ==========================================================
# STEP 6: INDIVIDUAL HISTOGRAMS
# ==========================================================

for i, column in enumerate(numeric_columns):

    values = []

    for value in df[column]:

        if pd.notna(value):
            values.append(float(value))

    if len(values) == 0:
        continue

    mean_value = sum(values) / len(values)

    sorted_values = sorted(values)

    n = len(sorted_values)

    if n % 2 == 1:
        median_value = sorted_values[n // 2]
    else:
        median_value = (
            sorted_values[n // 2 - 1]
            + sorted_values[n // 2]
        ) / 2

    fig, ax = plt.subplots(figsize=(9, 5))

    # Raw Matplotlib histogram
    ax.hist(
        values,
        bins=15,
        color=colors[i % len(colors)],
        edgecolor="black",
        alpha=0.80
    )

    # Mean annotation line
    ax.axvline(
        mean_value,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {mean_value:.2f}"
    )

    # Median annotation line
    ax.axvline(
        median_value,
        color="green",
        linestyle="-.",
        linewidth=2,
        label=f"Median = {median_value:.2f}"
    )

    # Annotation
    ax.annotate(
        f"Mean: {mean_value:.2f}",
        xy=(mean_value, ax.get_ylim()[1] * 0.80),
        color="red",
        fontsize=10
    )

    ax.set_title(
        f"Distribution of {column}",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel(column, fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)

    ax.grid(
        axis="y",
        linestyle=":",
        alpha=0.5
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        f"outputs/histogram_{column}.png",
        dpi=300
    )

    plt.show()

# ==========================================================
# STEP 7: COMBINED HISTOGRAM SUBPLOTS
# ==========================================================

number_of_columns = 3

number_of_rows = math.ceil(
    len(numeric_columns) / number_of_columns
)

fig, axes = plt.subplots(
    number_of_rows,
    number_of_columns,
    figsize=(16, 4 * number_of_rows)
)

# Convert axes to a flat array for easy iteration
axes = np.array(axes).reshape(-1)

for i, column in enumerate(numeric_columns):

    values = []

    for value in df[column]:

        if pd.notna(value):
            values.append(float(value))

    if len(values) == 0:
        continue

    axes[i].hist(
        values,
        bins=15,
        color=colors[i % len(colors)],
        edgecolor="black",
        alpha=0.80
    )

    axes[i].set_title(
        column,
        fontsize=12,
        fontweight="bold"
    )

    axes[i].set_xlabel(column)
    axes[i].set_ylabel("Frequency")

    axes[i].grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

# Remove unused subplot areas
for j in range(len(numeric_columns), len(axes)):
    fig.delaxes(axes[j])

fig.suptitle(
    "Distribution of All Numerical Features",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "outputs/all_numeric_histograms.png",
    dpi=300
)

plt.show()

# ==========================================================
# STEP 8: COMPARATIVE BOX PLOT
# ==========================================================

box_data = []

box_labels = []

for column in numeric_columns:

    values = []

    for value in df[column]:

        if pd.notna(value):
            values.append(float(value))

    if len(values) > 0:

        box_data.append(values)
        box_labels.append(column)

fig, ax = plt.subplots(figsize=(14, 7))

bp = ax.boxplot(
    box_data,
    patch_artist=True,
    showmeans=True,
    meanline=True
)

# Custom colors for box plots
for i, box in enumerate(bp["boxes"]):

    box.set_facecolor(colors[i % len(colors)])
    box.set_alpha(0.70)

for median in bp["medians"]:

    median.set_color("red")
    median.set_linewidth(2)

for whisker in bp["whiskers"]:

    whisker.set_color("black")

for cap in bp["caps"]:

    cap.set_color("black")

for mean in bp["means"]:

    mean.set_color("green")
    mean.set_linewidth(2)

ax.set_xticks(range(1, len(box_labels) + 1))

ax.set_xticklabels(
    box_labels,
    rotation=45,
    ha="right"
)

ax.set_title(
    "Comparative Box Plot of Numerical Features",
    fontsize=16,
    fontweight="bold"
)

ax.set_ylabel("Values")

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

plt.savefig(
    "outputs/comparative_boxplot.png",
    dpi=300
)

plt.show()

# ==========================================================
# STEP 9: NORMALIZED COMPARATIVE HISTOGRAM
# ==========================================================

# Standardize values manually using mean and standard deviation.
# This helps compare features that have different scales.

fig, ax = plt.subplots(figsize=(12, 7))

for i, column in enumerate(numeric_columns):

    values = []

    for value in df[column]:

        if pd.notna(value):
            values.append(float(value))

    if len(values) < 2:
        continue

    mean_value = sum(values) / len(values)

    variance = sum(
        (value - mean_value) ** 2
        for value in values
    ) / (len(values) - 1)

    std_value = math.sqrt(variance)

    if std_value == 0:
        continue

    standardized_values = []

    for value in values:

        standardized_values.append(
            (value - mean_value) / std_value
        )

    ax.hist(
        standardized_values,
        bins=15,
        alpha=0.35,
        label=column,
        color=colors[i % len(colors)],
        edgecolor="black"
    )

ax.set_title(
    "Comparative Standardized Distributions",
    fontsize=16,
    fontweight="bold"
)

ax.set_xlabel("Standardized Value (Z-score)")
ax.set_ylabel("Frequency")

ax.grid(
    linestyle="--",
    alpha=0.4
)

ax.legend(
    fontsize=8,
    loc="best"
)

plt.tight_layout()

plt.savefig(
    "outputs/comparative_standardized_histogram.png",
    dpi=300
)

plt.show()

# ==========================================================
# STEP 10: CORRELATION HEATMAP USING MATPLOTLIB
# ==========================================================

# Calculate correlation matrix for numerical columns
correlation_matrix = df[numeric_columns].corr()

fig, ax = plt.subplots(figsize=(12, 9))

image = ax.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

# Add color bar
fig.colorbar(
    image,
    ax=ax,
    label="Correlation"
)

ax.set_xticks(range(len(numeric_columns)))
ax.set_yticks(range(len(numeric_columns)))

ax.set_xticklabels(
    numeric_columns,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(numeric_columns)

# Add correlation annotations
for row in range(len(numeric_columns)):

    for column in range(len(numeric_columns)):

        value = correlation_matrix.iloc[row, column]

        if pd.notna(value):

            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black"
            )

ax.set_title(
    "Correlation Heatmap of Numerical Features",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "outputs/correlation_heatmap.png",
    dpi=300
)

plt.show()

# ==========================================================
# STEP 11: SCATTER PLOT COMPARISON
# ==========================================================

# Find usable numerical columns excluding the target
# from feature selection when possible.

target_candidates = [
    "target",
    "output",
    "num",
    "HeartDisease",
    "heart_disease"
]

target_column = None

for candidate in target_candidates:

    if candidate in df.columns:
        target_column = candidate
        break

scatter_columns = [
    column for column in numeric_columns
    if column != target_column
]

if len(scatter_columns) >= 2:

    x_column = scatter_columns[0]
    y_column = scatter_columns[1]

    fig, ax = plt.subplots(figsize=(9, 6))

    if target_column is not None:

        scatter = ax.scatter(
            df[x_column],
            df[y_column],
            c=df[target_column],
            cmap="coolwarm",
            alpha=0.70,
            edgecolors="black"
        )

        fig.colorbar(
            scatter,
            ax=ax,
            label=target_column
        )

    else:

        ax.scatter(
            df[x_column],
            df[y_column],
            color="blue",
            alpha=0.70,
            edgecolors="black"
        )

    ax.set_title(
        f"{x_column} vs {y_column}",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)

    ax.grid(
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/scatter_comparison.png",
        dpi=300
    )

    plt.show()

# ==========================================================
# STEP 12: SAVE NUMERICAL SUMMARY
# ==========================================================

summary = df[numeric_columns].describe()

summary.to_csv(
    "outputs/numerical_summary.csv"
)

print("\nNumerical Summary:")
print(summary)

# ==========================================================
# STEP 13: FINAL MESSAGE
# ==========================================================

print("\n====================================")
print("ALL VISUALIZATIONS CREATED SUCCESSFULLY")
print("====================================")

print("\nSaved plots inside the outputs folder:")
print("1. Individual histograms")
print("2. Combined numerical histograms")
print("3. Comparative box plot")
print("4. Standardized comparative histogram")
print("5. Correlation heatmap")
print("6. Scatter plot")
print("7. Numerical summary CSV")
