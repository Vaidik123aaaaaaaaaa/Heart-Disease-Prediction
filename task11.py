
# ==============================================================
# HEART DISEASE PREDICTION
# NUMERICAL COLUMN DISTRIBUTION VISUALIZATION
# RAW MATPLOTLIB ONLY
# ==============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================
# TASK 1: LOAD DATASET
# ==============================================================

df = pd.read_csv("heart.csv")

print("=" * 60)
print("HEART DISEASE DATASET")
print("=" * 60)

print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

# ==============================================================
# TASK 2: IDENTIFY NUMERICAL COLUMNS
# ==============================================================

numerical_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nNumerical columns:")
print(numerical_columns)

# Remove columns that contain no data
numerical_columns = [
    col for col in numerical_columns
    if df[col].notna().any()
]

if len(numerical_columns) == 0:

    print("No numerical columns found!")

    exit()

# ==============================================================
# TASK 3: CUSTOM VISUALIZATION SETTINGS
# ==============================================================

# Custom colors
colors = [
    "#3498DB",
    "#E67E22",
    "#2ECC71",
    "#9B59B6",
    "#E74C3C",
    "#1ABC9C",
    "#F1C40F",
    "#34495E"
]

# Custom background
background_color = "#F4F7FA"

# ==============================================================
# TASK 4: HISTOGRAMS FOR ALL NUMERICAL COLUMNS
# ==============================================================

number_of_columns = 3

number_of_rows = int(
    np.ceil(len(numerical_columns) / number_of_columns)
)

fig, axes = plt.subplots(
    number_of_rows,
    number_of_columns,
    figsize=(18, 5 * number_of_rows)
)

# Convert axes to 1D array
axes = np.array(axes).reshape(-1)

fig.patch.set_facecolor(background_color)

for i, column in enumerate(numerical_columns):

    ax = axes[i]

    data = df[column].dropna()

    color = colors[i % len(colors)]

    ax.set_facecolor("white")

    # Histogram
    counts, bins, patches = ax.hist(
        data,
        bins=20,
        color=color,
        edgecolor="black",
        alpha=0.85
    )

    # Mean
    mean_value = data.mean()

    # Median
    median_value = data.median()

    # Standard deviation
    std_value = data.std()

    # Mean line
    ax.axvline(
        mean_value,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean_value:.2f}"
    )

    # Median line
    ax.axvline(
        median_value,
        color="green",
        linestyle=":",
        linewidth=2,
        label=f"Median: {median_value:.2f}"
    )

    # Annotation
    ax.annotate(
        f"Mean = {mean_value:.2f}",
        xy=(mean_value, max(counts)),
        xytext=(10, 10),
        textcoords="offset points",
        color="red",
        fontsize=9
    )

    ax.set_title(
        f"Distribution of {column}",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel(column, fontsize=11)

    ax.set_ylabel("Frequency", fontsize=11)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3
    )

    ax.legend(fontsize=9)

# Hide unused plots
for j in range(i + 1, len(axes)):

    axes[j].set_visible(False)

fig.suptitle(
    "Numerical Feature Distributions",
    fontsize=20,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "numerical_histograms.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==============================================================
# TASK 5: COMPARATIVE BOXPLOT FOR ALL NUMERICAL COLUMNS
# ==============================================================

fig, ax = plt.subplots(
    figsize=(16, 8)
)

fig.patch.set_facecolor(background_color)

ax.set_facecolor("white")

# Prepare numerical data
box_data = []

box_labels = []

for column in numerical_columns:

    values = df[column].dropna()

    if len(values) > 0:

        box_data.append(values)

        box_labels.append(column)

# Create boxplot
box_plot = ax.boxplot(
    box_data,
    patch_artist=True,
    showmeans=True,
    meanline=True,
    notch=False,
    vert=True
)

# Custom box colors
for i, box in enumerate(box_plot["boxes"]):

    box.set_facecolor(
        colors[i % len(colors)]
    )

    box.set_alpha(0.7)

    box.set_edgecolor("black")

# Customize median lines
for median in box_plot["medians"]:

    median.set_color("red")

    median.set_linewidth(2)

# Customize whiskers
for whisker in box_plot["whiskers"]:

    whisker.set_color("black")

# Customize caps
for cap in box_plot["caps"]:

    cap.set_color("black")

ax.set_xticks(
    range(1, len(box_labels) + 1)
)

ax.set_xticklabels(
    box_labels,
    rotation=45,
    ha="right"
)

ax.set_title(
    "Comparative Boxplot of Numerical Features",
    fontsize=18,
    fontweight="bold"
)

ax.set_xlabel("Numerical Columns")

ax.set_ylabel("Values")

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

plt.tight_layout()

plt.savefig(
    "numerical_boxplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==============================================================
# TASK 6: CORRELATION HEATMAP USING RAW MATPLOTLIB
# ==============================================================

correlation = df[numerical_columns].corr()

fig, ax = plt.subplots(
    figsize=(12, 10)
)

fig.patch.set_facecolor(background_color)

ax.set_facecolor("white")

# Heatmap
heatmap = ax.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

# Add colorbar
colorbar = plt.colorbar(
    heatmap,
    ax=ax
)

colorbar.set_label("Correlation Coefficient")

# Axis labels
ax.set_xticks(
    np.arange(len(numerical_columns))
)

ax.set_yticks(
    np.arange(len(numerical_columns))
)

ax.set_xticklabels(
    numerical_columns,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(
    numerical_columns
)

# Add correlation values inside cells
for i in range(len(numerical_columns)):

    for j in range(len(numerical_columns)):

        value = correlation.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="black",
            fontsize=8
        )

ax.set_title(
    "Correlation Heatmap of Numerical Features",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==============================================================
# TASK 7: SCATTER PLOTS - COMPARISON OF NUMERICAL FEATURES
# ==============================================================

# Find target column automatically
possible_targets = [
    "target",
    "HeartDisease",
    "heart_disease",
    "output",
    "class"
]

target_column = None

for column in possible_targets:

    if column in df.columns:

        target_column = column

        break

print("\nTarget column:", target_column)

# Remove target column from feature selection
feature_columns = numerical_columns.copy()

if target_column in feature_columns:

    feature_columns.remove(target_column)

# Select first four numerical features
selected_features = feature_columns[:4]

print("\nFeatures used for scatter plots:")
print(selected_features)

if len(selected_features) >= 2:

    # Create scatter plots
    number_of_plots = len(selected_features) - 1

    fig, axes = plt.subplots(
        1,
        number_of_plots,
        figsize=(7 * number_of_plots, 6)
    )

    if number_of_plots == 1:

        axes = [axes]

    fig.patch.set_facecolor(background_color)

    for i in range(number_of_plots):

        ax = axes[i]

        x_column = selected_features[i]

        y_column = selected_features[i + 1]

        ax.set_facecolor("white")

        # Scatter plot
        ax.scatter(
            df[x_column],
            df[y_column],
            color=colors[i % len(colors)],
            alpha=0.6,
            edgecolors="black",
            s=50
        )

        # Calculate correlation
        corr_value = df[x_column].corr(
            df[y_column]
        )

        # Annotation
        ax.text(
            0.05,
            0.95,
            f"Correlation = {corr_value:.2f}",
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment="top",
            bbox=dict(
                facecolor="white",
                alpha=0.8,
                edgecolor="black"
            )
        )

        ax.set_title(
            f"{x_column} vs {y_column}",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xlabel(x_column)

        ax.set_ylabel(y_column)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

    plt.tight_layout()

    plt.savefig(
        "scatter_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ==============================================================
# TASK 8: FEATURE COMPARISON BY HEART DISEASE TARGET
# ==============================================================

if target_column is not None:

    if len(feature_columns) > 0:

        selected_column = feature_columns[0]

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        fig.patch.set_facecolor(background_color)

        ax.set_facecolor("white")

        # Find target groups
        target_groups = df[target_column].dropna().unique()

        group_data = []

        group_labels = []

        for group in target_groups:

            values = df.loc[
                df[target_column] == group,
                selected_column
            ].dropna()

            group_data.append(values)

            group_labels.append(
                str(group)
            )

        # Comparative boxplot
        group_box = ax.boxplot(
            group_data,
            patch_artist=True,
            showmeans=True
        )

        for i, box in enumerate(group_box["boxes"]):

            box.set_facecolor(
                colors[i % len(colors)]
            )

            box.set_alpha(0.7)

        ax.set_xticks(
            range(1, len(group_labels) + 1)
        )

        ax.set_xticklabels(group_labels)

        ax.set_title(
            f"{selected_column} Comparison by {target_column}",
            fontsize=16,
            fontweight="bold"
        )

        ax.set_xlabel(
            f"{target_column} Group"
        )

        ax.set_ylabel(
            selected_column
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.4
        )

        plt.tight_layout()

        plt.savefig(
            "target_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()


# ==============================================================
# TASK 9: NUMERICAL STATISTICAL ANALYSIS
# ==============================================================

print("\n" + "=" * 60)

print("NUMERICAL STATISTICAL ANALYSIS")

print("=" * 60)

for column in numerical_columns:

    data = df[column].dropna()

    print("\nColumn:", column)

    print("Mean:", round(data.mean(), 2))

    print("Median:", round(data.median(), 2))

    print("Standard Deviation:", round(data.std(), 2))

    print("Minimum:", data.min())

    print("Maximum:", data.max())

    print("Skewness:", round(data.skew(), 2))


# ==============================================================
# TASK 10: FINAL RESULT
# ==============================================================

print("\n" + "=" * 60)

print("VISUALIZATION TASK COMPLETED SUCCESSFULLY!")

print("=" * 60)

print("Generated graph files:")

print("1. numerical_histograms.png")

print("2. numerical_boxplots.png")

print("3. correlation_heatmap.png")

print("4. scatter_comparison.png")

print("5. target_comparison.png (if target column found)")

print("\nAll numerical columns analyzed.")
