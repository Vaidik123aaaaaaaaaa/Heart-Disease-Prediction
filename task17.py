
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import math


# ==========================================
# STEP 1: LOAD HEART DISEASE DATASET
# ==========================================

df = pd.read_csv("heart.csv")

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)


# ==========================================
# STEP 2: IDENTIFY NUMERICAL COLUMNS
# ==========================================

numerical_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

# Exclude target/output columns from feature plots
target_columns = [
    "target", "output", "num", "heart_disease"
]

numerical_columns = [
    col for col in numerical_columns
    if col.lower() not in target_columns
]

print("\nNumerical Features:")
print(numerical_columns)

print("\nTotal Numerical Features:", len(numerical_columns))


# ==========================================
# STEP 3: CREATE OUTPUT FOLDER
# ==========================================

output_folder = "histogram_outputs"

os.makedirs(output_folder, exist_ok=True)


# ==========================================
# STEP 4: MANUAL BINNING FUNCTION
# ==========================================

def manual_binning(values, number_of_bins):

    minimum = min(values)
    maximum = max(values)

    # Handle constant values
    if minimum == maximum:

        edges = [
            minimum - 0.5,
            maximum + 0.5
        ]

        frequencies = [len(values)]

        return edges, frequencies

    # Calculate bin width manually
    bin_width = (
        maximum - minimum
    ) / number_of_bins

    # Create bin edges manually
    edges = []

    for i in range(number_of_bins + 1):

        edge = minimum + i * bin_width

        edges.append(edge)

    # Ensure last edge is exactly maximum
    edges[-1] = maximum

    # Initialize frequency with zero
    frequencies = [0] * number_of_bins

    # Calculate frequency manually
    for value in values:

        bin_index = int(
            (value - minimum) / bin_width
        )

        # Include maximum value in last bin
        if bin_index >= number_of_bins:

            bin_index = number_of_bins - 1

        if bin_index < 0:

            bin_index = 0

        frequencies[bin_index] += 1

    return edges, frequencies


# ==========================================
# STEP 5: CREATE CUSTOM HISTOGRAM FUNCTION
# ==========================================

def create_manual_histogram(data, column):

    print("\nProcessing:", column)

    # Convert column to numeric values
    values = pd.to_numeric(
        data[column],
        errors="coerce"
    )

    # Remove missing and infinite values
    values = values.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna().tolist()

    # Check empty data
    if len(values) == 0:

        print("No valid numerical data:", column)

        return

    # Convert to float
    values = [float(x) for x in values]

    # --------------------------------------
    # Calculate minimum and maximum
    # --------------------------------------

    minimum = min(values)
    maximum = max(values)

    # --------------------------------------
    # Calculate number of bins
    # Sturges' rule
    # --------------------------------------

    number_of_bins = max(
        1,
        math.ceil(
            1 + math.log2(len(values))
        )
    )

    # Limit bins for readability
    number_of_bins = min(
        number_of_bins,
        20
    )

    # --------------------------------------
    # Perform manual binning
    # --------------------------------------

    edges, frequencies = manual_binning(
        values,
        number_of_bins
    )

    # --------------------------------------
    # Calculate bin centers and widths
    # --------------------------------------

    centers = []
    widths = []

    for i in range(len(frequencies)):

        center = (
            edges[i] + edges[i + 1]
        ) / 2

        width = (
            edges[i + 1] - edges[i]
        )

        centers.append(center)

        widths.append(width)

    # --------------------------------------
    # DISPLAY FREQUENCY TABLE
    # --------------------------------------

    print("\nFrequency Table for", column)

    print("--------------------------------")

    for i in range(len(frequencies)):

        print(
            f"{edges[i]:.2f} - "
            f"{edges[i + 1]:.2f} : "
            f"{frequencies[i]}"
        )

    print("--------------------------------")

    # ======================================
    # STEP 6: DRAW HISTOGRAM MANUALLY
    # ======================================

    plt.figure(figsize=(10, 6))

    # Draw bars using raw Matplotlib bar command
    plt.bar(
        centers,
        frequencies,
        width=widths,
        edgecolor="black",
        alpha=0.8,
        align="center"
    )

    # --------------------------------------
    # Add frequency annotations
    # --------------------------------------

    for x, y in zip(centers, frequencies):

        plt.text(
            x,
            y,
            str(y),
            ha="center",
            va="bottom",
            fontsize=9
        )

    # --------------------------------------
    # Add title and labels
    # --------------------------------------

    plt.title(
        f"Histogram of {column}",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel(
        column,
        fontsize=12
    )

    plt.ylabel(
        "Frequency (Number of Patients)",
        fontsize=12
    )

    # --------------------------------------
    # Customize graph
    # --------------------------------------

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    plt.xticks(
        centers,
        [
            f"{edges[i]:.1f}\n-\n{edges[i+1]:.1f}"
            for i in range(len(frequencies))
        ],
        rotation=0,
        fontsize=8
    )

    plt.tight_layout()

    # ======================================
    # STEP 7: SAVE HISTOGRAM
    # ======================================

    filename = (
        column.replace(" ", "_")
        + "_histogram.png"
    )

    filepath = os.path.join(
        output_folder,
        filename
    )

    plt.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nGraph saved:", filepath)

    plt.show()

    plt.close()


# ==========================================
# STEP 8: GENERATE HISTOGRAMS FOR ALL FEATURES
# ==========================================

print("\nGenerating Manual Histograms...")

for column in numerical_columns:

    create_manual_histogram(
        df,
        column
    )


# ==========================================
# STEP 9: FINAL SUMMARY
# ==========================================

print("\n================================")

print("MANUAL HISTOGRAM ANALYSIS COMPLETED")

print("================================")

print("Total Numerical Features:",
      len(numerical_columns))

print("Total Histograms Created:",
      len(numerical_columns))

print("Output Folder:", output_folder)

print("\nAll Histograms Saved Successfully!")
