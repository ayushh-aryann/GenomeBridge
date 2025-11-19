import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Make sure the folder exists
os.makedirs("figures", exist_ok=True)

# Load dataset
df = pd.read_csv("processed_with_divergence_augmented.csv")
print("✅ Using data with ages:", df.shape)

# 1. Distribution of Estimated Mutation Ages
if "Estimated_Age" in df.columns:
    plt.figure(figsize=(8, 6))
    sns.histplot(df["Estimated_Age"].dropna(), bins=30, kde=True)
    plt.xlabel("Estimated Age (years, log scale)")
    plt.ylabel("Count")
    plt.xscale("log")
    plt.title("Distribution of Estimated Mutation Ages (log scale)")
    plt.tight_layout()
    plt.savefig("figures/distribution_estimated_ages.png", dpi=300)
    plt.close()

# 2. Estimated Age by Pathogenic Label
if "Pathogenic_Label" in df.columns and "Estimated_Age" in df.columns:
    plt.figure(figsize=(8, 6))
    sns.boxplot(x="Pathogenic_Label", y="Estimated_Age", data=df)
    plt.yscale("log")
    plt.xlabel("Pathogenic Label (0 = Benign, 1 = Pathogenic)")
    plt.ylabel("Estimated Age (years, log scale)")
    plt.title("Estimated Age by Pathogenic Label")
    plt.tight_layout()
    plt.savefig("figures/age_by_pathogenic_label.png", dpi=300)
    plt.close()

# 3. Estimated Age vs Sequence Length
if "Sequence_Length" in df.columns and "Estimated_Age" in df.columns:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x="Sequence_Length", y="Estimated_Age", data=df, alpha=0.6)
    plt.yscale("log")
    plt.xlabel("Sequence length (bases)")
    plt.ylabel("Estimated Age (years, log scale)")
    plt.title("Estimated Age vs Sequence Length")
    plt.tight_layout()
    plt.savefig("figures/age_vs_sequence_length.png", dpi=300)
    plt.close()

print("📊 All available plots saved in the 'figures/' folder.")
