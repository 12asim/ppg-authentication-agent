import pandas as pd
from pathlib import Path


DATA_DIR = Path("data/v2")
DATA_DIR.mkdir(parents=True, exist_ok=True)


df1 = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6],
    "feature_1": [2.1, 3.2, 1.4, 5.5, 6.1, 2.9],
    "feature_2": [7.1, 6.5, 8.2, 3.3, 2.8, 7.7],
    "label": ["A", "A", "B", "B", "A", "B"]
})

df2 = pd.DataFrame({
    "id": [7, 8, 9, 10, 11, 12],
    "feature_1": [3.5, 6.2, 1.8, 5.1, 2.6, 6.8],
    "feature_2": [6.8, 2.9, 8.5, 3.7, 7.3, 2.5],
    "label": ["A", "B", "B", "B", "A", "B"]
})

df1.to_csv(DATA_DIR / "classification_part1.csv", index=False)
df2.to_excel(DATA_DIR / "classification_part2.xlsx", index=False)


features_a = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6],
    "feature_1": [2.1, 3.2, 1.4, 5.5, 6.1, 2.9],
    "feature_2": [7.1, 6.5, 8.2, 3.3, 2.8, 7.7],
    "label": ["A", "A", "B", "B", "A", "B"]
})

features_b = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6],
    "feature_3": [0.4, 0.7, 1.2, 1.5, 0.3, 1.1],
    "feature_4": [10, 12, 15, 18, 9, 16]
})

features_a.to_csv(DATA_DIR / "features_a.csv", index=False)
features_b.to_excel(DATA_DIR / "features_b.xlsx", index=False)


print("Sample v2 datasets created.")