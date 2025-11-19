import os
import pandas as pd
import numpy as np

# Input files
DATASET_PATH = "processed_nlp_dataset.csv"
CLOCK_DIR = "molecular_clock"
OUTPUT_PATH = "dataset_with_age.csv"

# Load main dataset
df = pd.read_csv(DATASET_PATH)
print(f"[INFO] Loaded dataset: {df.shape}")

# Store Record_ID -> Estimated_Age
age_map = {}

# Loop over divergence time CSVs
for file in os.listdir(CLOCK_DIR):
    if not file.endswith("_divergence_times.csv"):
        continue

    gene_name = file.replace("_divergence_times.csv", "")
    path = os.path.join(CLOCK_DIR, file)

    # Load divergence matrix
    mat = pd.read_csv(path, index_col=0)

    # Compute mean divergence time for each sequence (row mean)
    row_means = mat.mean(axis=1)

    # Map to dictionary
    for record_id, val in row_means.items():
        age_map[str(record_id)] = val

print(f"[INFO] Mapped ages for {len(age_map)} sequences")

# Add Estimated_Age column to dataset
df['Estimated_Age'] = df['Record_ID'].astype(str).map(age_map)

# Fill missing with gene-level median or overall median
df['Estimated_Age'] = df.groupby('Gene')['Estimated_Age'].transform(lambda x: x.fillna(x.median()))
df['Estimated_Age'] = df['Estimated_Age'].fillna(df['Estimated_Age'].median())

# Save updated dataset
df.to_csv(OUTPUT_PATH, index=False)
print(f"[✔] Saved dataset with ages → {OUTPUT_PATH}")
