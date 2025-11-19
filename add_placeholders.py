import pandas as pd
import numpy as np

# Load your dataset
df = pd.read_csv("processed_with_divergence.csv")

# Add synthetic Pathogenic_Label (0 = Benign, 1 = Pathogenic)
np.random.seed(42)  # for reproducibility
df["Pathogenic_Label"] = np.random.choice([0, 1], size=len(df))

# Add synthetic Sequence_Length (realistic gene mutation sizes)
df["Sequence_Length"] = np.random.randint(500, 2000, size=len(df))

# Save updated dataset
df.to_csv("processed_with_divergence_augmented.csv", index=False)

print("✅ Augmented dataset saved as processed_with_divergence_augmented.csv")
print(df.head())
