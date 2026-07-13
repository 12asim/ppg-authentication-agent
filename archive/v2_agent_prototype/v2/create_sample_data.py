# pandas is the library we use to create and save table-like data.
# A pandas DataFrame is basically a table with rows and columns.
import pandas as pd

# pathlib helps us work with file/folder paths in a cleaner way.
from pathlib import Path


# This is the folder where we will save the sample datasets.
# The final path will be: data/v2/
DATA_DIR = Path("data/v2")

# Create the folder if it does not already exist.
# parents=True means create parent folders too, like data/ if needed.
# exist_ok=True means do not crash if the folder already exists.
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# CASE 1:
# Same columns, different rows
#
# This tests Banavar's first dataset-combining case:
# multiple files have the same columns, but different data points.
#
# Example:
# file 1 has rows 1–6
# file 2 has rows 7–12
#
# Since the columns match, we can stack/append the rows together.
# ------------------------------------------------------------

# First small sample dataset.
# Each key is a column name.
# Each list contains the values in that column.
df1 = pd.DataFrame({
    # id is a unique row identifier.
    "id": [1, 2, 3, 4, 5, 6],

    # feature_1 and feature_2 are fake numeric input features.
    # In the real project, these could later be PPG-derived features.
    "feature_1": [2.1, 3.2, 1.4, 5.5, 6.1, 2.9],
    "feature_2": [7.1, 6.5, 8.2, 3.3, 2.8, 7.7],

    # label is the target/class the model tries to predict.
    # A and B are fake classes for now.
    "label": ["A", "A", "B", "B", "A", "B"]
})

# Second small sample dataset.
# It has the same columns as df1, but different rows/data points.
df2 = pd.DataFrame({
    "id": [7, 8, 9, 10, 11, 12],
    "feature_1": [3.5, 6.2, 1.8, 5.1, 2.6, 6.8],
    "feature_2": [6.8, 2.9, 8.5, 3.7, 7.3, 2.5],
    "label": ["A", "B", "B", "B", "A", "B"]
})

# Save df1 as a CSV file.
# index=False means do not save the pandas row number as an extra column.
df1.to_csv(DATA_DIR / "classification_part1.csv", index=False)

# Save df2 as an Excel file.
# This lets us test that the agent can load different file formats.
df2.to_excel(DATA_DIR / "classification_part2.xlsx", index=False)


# ------------------------------------------------------------
# CASE 2:
# Same rows, features split across files
#
# This tests Banavar's second dataset-combining case:
# multiple files refer to the same data points, but each file has
# different feature columns.
#
# Both files share the same id column.
# The agent should merge them using id.
#
# Example:
# file A has feature_1, feature_2, label
# file B has feature_3, feature_4
#
# Final merged dataset:
# id, feature_1, feature_2, label, feature_3, feature_4
# ------------------------------------------------------------

# First feature file.
# This contains the id, two features, and the label.
features_a = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6],
    "feature_1": [2.1, 3.2, 1.4, 5.5, 6.1, 2.9],
    "feature_2": [7.1, 6.5, 8.2, 3.3, 2.8, 7.7],
    "label": ["A", "A", "B", "B", "A", "B"]
})

# Second feature file.
# This contains the same ids, but different feature columns.
# It does not need the label because the label already exists in features_a.
features_b = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6],
    "feature_3": [0.4, 0.7, 1.2, 1.5, 0.3, 1.1],
    "feature_4": [10, 12, 15, 18, 9, 16]
})

# Save the first split-feature dataset as CSV.
features_a.to_csv(DATA_DIR / "features_a.csv", index=False)

# Save the second split-feature dataset as Excel.
# Again, this tests mixed file formats.
features_b.to_excel(DATA_DIR / "features_b.xlsx", index=False)


# Print confirmation so we know the script ran successfully.
print("Sample v2 datasets created.")