
import pandas as pd
import math
import os
import matplotlib.pyplot as plt



FILE_PATH = "heart.csv"

OUTPUT_FOLDER = "outputs"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("=" * 60)
print("HEART DISEASE - MANUAL STATISTICAL ANALYSIS")
print("=" * 60)



df = pd.read_csv(FILE_PATH)

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())




numeric_data = {}

for col in df.columns:

    values = []

    for value in df[col]:

        try:

            number = float(value)

            if not math.isnan(number):
                values.append(number)

        except (ValueError, TypeError):
            continue

    # Select columns containing numerical values.
    # Ignore columns that have no valid numbers.

    if len(values) > 0:

        numeric_data[col] = values


print("\nNumerical Columns:")

for col in numeric_data:
    print(col)


# ==========================================
# 4. MANUAL MEAN CALCULATION
# ==========================================

def calculate_mean(values):

    total = 0

    count = 0

    for value in values:

        total = total + value

        count = count + 1

    if count == 0:
        return None

    mean = total / count

    return mean


# ==========================================
# 5. MANUAL MEDIAN CALCULATION
# ==========================================

def calculate_median(values):

    sorted_values = []

    for value in values:
        sorted_values.append(value)

    # Manual bubble sort
    n = len(sorted_values)

    for i in range(n):

        for j in range(0, n - i - 1):

            if sorted_values[j] > sorted_values[j + 1]:

                temp = sorted_values[j]

                sorted_values[j] = sorted_values[j + 1]

                sorted_values[j + 1] = temp

    if n == 0:
        return None

    middle = n // 2

    if n % 2 == 1:

        return sorted_values[middle]

    else:

        return (
            sorted_values[middle - 1]
            + sorted_values[middle]
        ) / 2


# ==========================================
# 6. MANUAL MODE CALCULATION
# ==========================================

def calculate_mode(values):

    frequency = {}

    for value in values:

        if value in frequency:

            frequency[value] += 1

        else:

            frequency[value] = 1

    if len(frequency) == 0:
        return None

    maximum_frequency = 0

    for value in frequency:

        if frequency[value] > maximum_frequency:

            maximum_frequency = frequency[value]

    modes = []

    for value in frequency:

        if frequency[value] == maximum_frequency:

            modes.append(value)

    return modes


# ==========================================
# 7. MANUAL MINIMUM CALCULATION
# ==========================================

def calculate_minimum(values):

    if len(values) == 0:
        return None

    minimum = values[0]

    for value in values:

        if value < minimum:

            minimum = value

    return minimum


# ==========================================
# 8. MANUAL MAXIMUM CALCULATION
# ==========================================

def calculate_maximum(values):

    if len(values) == 0:
        return None

    maximum = values[0]

    for value in values:

        if value > maximum:

            maximum = value

    return maximum


# ==========================================
# 9. MANUAL STANDARD DEVIATION
# ==========================================

def calculate_std(values):

    n = len(values)

    if n < 2:
        return None

    # Step 1: Calculate mean
    mean = calculate_mean(values)

    # Step 2: Calculate squared differences
    total_squared_difference = 0

    for value in values:

        difference = value - mean

        squared_difference = difference * difference

        total_squared_difference += squared_difference

    # Step 3: Calculate sample variance
    variance = total_squared_difference / (n - 1)

    # Step 4: Square root of variance
    standard_deviation = math.sqrt(variance)

    return standard_deviation


# ==========================================
# 10. CALCULATE ALL STATISTICS
# ==========================================

results = []

print("\n")
print("=" * 100)

print(
    "{:<15} {:<12} {:<12} {:<15} {:<12} {:<12} {:<12}".format(
        "Column",
        "Mean",
        "Median",
        "Mode",
        "Minimum",
        "Maximum",
        "Std"
    )
)

print("=" * 100)


for col, values in numeric_data.items():

    mean = calculate_mean(values)

    median = calculate_median(values)

    mode = calculate_mode(values)

    minimum = calculate_minimum(values)

    maximum = calculate_maximum(values)

    std = calculate_std(values)

    mode_text = (
        ", ".join(str(round(x, 3)) for x in mode)
        if mode is not None else "N/A"
    )

    print(
        "{:<15} {:<12} {:<12} {:<15} {:<12} {:<12} {:<12}".format(
            col,
            round(mean, 3),
            round(median, 3),
            mode_text,
            round(minimum, 3),
            round(maximum, 3),
            round(std, 3) if std is not None else "N/A"
        )
    )

    results.append({

        "Column": col,

        "Mean": mean,

        "Median": median,

        "Mode": mode_text,

        "Minimum": minimum,

        "Maximum": maximum,

        "Standard Deviation": std,

        "Count": len(values)

    })


print("=" * 100)


# ==========================================
# 11. SAVE STATISTICAL REPORT
# ==========================================

statistics_df = pd.DataFrame(results)

statistics_df.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "manual_statistics_report.csv"
    ),
    index=False
)

print("\nStatistical Report Saved Successfully!")


# ==========================================
# 12. MEAN VISUALIZATION
# ==========================================

plt.figure(figsize=(12, 6))

plt.bar(
    statistics_df["Column"],
    statistics_df["Mean"]
)

plt.title("Mean of Heart Disease Dataset")

plt.xlabel("Features")

plt.ylabel("Mean Values")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "mean_graph.png")
)

plt.show()


# ==========================================
# 13. MEDIAN VISUALIZATION
# ==========================================

plt.figure(figsize=(12, 6))

plt.bar(
    statistics_df["Column"],
    statistics_df["Median"]
)

plt.title("Median of Heart Disease Dataset")

plt.xlabel("Features")

plt.ylabel("Median Values")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "median_graph.png")
)

plt.show()


# ==========================================
# 14. STANDARD DEVIATION VISUALIZATION
# ==========================================

plt.figure(figsize=(12, 6))

plt.bar(
    statistics_df["Column"],
    statistics_df["Standard Deviation"]
)

plt.title("Standard Deviation of Heart Disease Dataset")

plt.xlabel("Features")

plt.ylabel("Standard Deviation")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "std_graph.png")
)

plt.show()


# ==========================================
# 15. FINAL PROJECT SUMMARY
# ==========================================

print("\n" + "=" * 60)

print("PROJECT COMPLETED SUCCESSFULLY")

print("=" * 60)

print("Total Numerical Columns:", len(numeric_data))

print("Total Statistics Calculated:", 6)

print("\nGenerated Files:")

for file in os.listdir(OUTPUT_FOLDER):

    print("-", file)

print("\nAll calculations performed manually!")
