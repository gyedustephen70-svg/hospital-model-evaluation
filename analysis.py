
# ==========================================================
# HOSPITAL MACHINE LEARNING MODEL EVALUATION
# Project: Hospital Model Performance Analysis
# ==========================================================

# Import required library
import pandas as pd
from pathlib import Path

# ----------------------------------------------------------
# 1. LOAD THE DATASET
# ----------------------------------------------------------

file_path = Path(__file__).resolve().parent / "hospital_model_evaluation.csv"

if not file_path.exists():
    raise FileNotFoundError(
        "hospital_model_evaluation.csv was not found. "
        "Make sure it is in the same folder as analysis.py."
    )

data = pd.read_csv(file_path)

print("=" * 65)
print("HOSPITAL MACHINE LEARNING MODEL EVALUATION")
print("=" * 65)

# ----------------------------------------------------------
# 2. CHECK THE DATASET
# ----------------------------------------------------------

print("\n1. DATASET OVERVIEW")

print("Number of models:", len(data))
print("Number of columns:", len(data.columns))

print("\nDataset columns:")
print(data.columns.tolist())

# ----------------------------------------------------------
# 3. CHECK REQUIRED COLUMNS
# ----------------------------------------------------------

required_columns = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(f"Missing required column: {column}")

# Convert performance columns to numeric values
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

for metric in metrics:
    data[metric] = pd.to_numeric(data[metric], errors="raise")

if data[required_columns].isnull().any().any():
    raise ValueError("The dataset contains missing values.")

if not data[metrics].apply(
    lambda column: column.between(0, 1).all()
).all():
    raise ValueError(
        "Expected evaluation metrics between 0 and 1."
    )

# ----------------------------------------------------------
# 4. DISPLAY THE DATASET
# ----------------------------------------------------------

print("\n2. HOSPITAL MODEL PERFORMANCE DATA")

print(data.to_string(index=False))

# ----------------------------------------------------------
# 5. STATISTICAL SUMMARY
# ----------------------------------------------------------

print("\n3. STATISTICAL SUMMARY")

print(data[metrics].describe().round(3))

# ----------------------------------------------------------
# 6. MODEL PERFORMANCE IN PERCENTAGES
# ----------------------------------------------------------

print("\n4. MODEL PERFORMANCE COMPARISON")

percentage_data = data.copy()

for metric in metrics:
    percentage_data[metric] = (
        percentage_data[metric] * 100
    ).round(2)

print(
    percentage_data.to_string(
        index=False,
        formatters={
            metric: lambda value: f"{value:.2f}%"
            for metric in metrics
        }
    )
)

# ----------------------------------------------------------
# 7. IDENTIFY THE BEST MODEL FOR EACH METRIC
# ----------------------------------------------------------

print("\n5. BEST PERFORMING MODEL")

for metric in metrics:

    best_index = data[metric].idxmax()

    best_model = data.loc[best_index, "Model"]

    best_score = data.loc[best_index, metric] * 100

    print(
        f"{metric}: {best_model} "
        f"({best_score:.2f}%)"
    )

# ----------------------------------------------------------
# 8. FINAL PROJECT OBSERVATION
# ----------------------------------------------------------

print("\n6. PROJECT OBSERVATION")

for metric in metrics:
    best_index = data[metric].idxmax()
    best_model = data.loc[best_index, "Model"]

    print(f"- Highest {metric}: {best_model}")

print("\nAnalysis completed successfully!")

print("=" * 65)
