import pandas as pd
import os

# Load preprocessed dataset
df = pd.read_csv("processed_nlp_dataset.csv")

# Normalize Gene column
df["Gene"] = df["Gene"].str.strip().str.upper()

# Path to molecular clock results
clock_dir = "molecular_clock"

# Collect divergence data
all_divergence = []

for file in os.listdir(clock_dir):
    if file.endswith("_divergence_times.csv"):
        path = os.path.join(clock_dir, file)
        temp_df = pd.read_csv(path)
        
        # Normalize Gene column in clock data
        temp_df["Gene"] = temp_df["Gene"].str.strip().str.upper()
        
        all_divergence.append(temp_df)

# Combine all divergence results
div_df = pd.concat(all_divergence, ignore_index=True)

# Get average age per gene (so each gene has one representative value)
gene_to_age = div_df.groupby("Gene")["Estimated_Age"].mean().to_dict()

# Map into main dataset
df["Estimated_Age"] = df["Gene"].map(gene_to_age)

# Save merged dataset
df.to_csv("processed_with_divergence.csv", index=False)

print("✅ Merged dataset saved as processed_with_divergence.csv")
print(df[["Record_ID", "Gene", "Estimated_Age"]].head(15))
