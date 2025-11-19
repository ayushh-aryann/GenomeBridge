# feature_enhancer_real.py
# Run: python feature_enhancer_real.py
import pandas as pd, numpy as np
from pathlib import Path

IN = "processed_with_divergence_augmented.csv"
OUT = "enhanced_real.csv"

def safe_log1p(x):
    return np.log1p(np.clip(x, a_min=0, a_max=None))

def main():
    print("Loading", IN)
    df = pd.read_csv(IN)
    n0 = len(df)
    print("Rows:", n0)

    # Fill numerics
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "Pathogenic_Label"]
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())

    # Basic token density: mutation tokens / sequence tokens
    if "DNA_Sequence_token_count" in df.columns and "Sequence_Length" in df.columns:
        df["mut_token_density"] = df["Mutation_Type_token_count"].fillna(0) / (df["DNA_Sequence_token_count"].replace(0,1))
        df["mut_token_density_log"] = safe_log1p(df["mut_token_density"] * 1e3)

    # Log transforms for skewed counts (add only if present)
    for c in ["Mutation_Type_token_count","Mutation_Detail_token_count","Disease_token_count",
              "Population_token_count","Record_ID_token_count","Gene_token_count","Sequence_Length"]:
        if c in df.columns:
            df[c + "_log1p"] = safe_log1p(df[c].fillna(0))

    # patients per token
    if "Number_of_Patients" in df.columns:
        df["patients_per_token"] = df["Number_of_Patients"].fillna(0) / (1 + df["Mutation_Type_token_count"].fillna(0))
        df["patients_per_token_log"] = safe_log1p(df["patients_per_token"])

    # seq length bins (quintiles)
    if "Sequence_Length" in df.columns:
        try:
            df["seq_len_bin"] = pd.qcut(df["Sequence_Length"].fillna(df["Sequence_Length"].median()), q=5, duplicates='drop').astype(str)
        except Exception:
            df["seq_len_bin"] = "len_bin_unknown"

    # interaction: gene + mutation type (high-cardinality but useful)
    if "Gene" in df.columns and "Mutation_Type" in df.columns:
        df["gene__mut"] = df["Gene"].astype(str) + "___" + df["Mutation_Type"].astype(str)

    # divergence proxy if not present: DNA token count / seq length
    if "Divergence" not in df.columns:
        if "DNA_Sequence_token_count" in df.columns and "Sequence_Length" in df.columns:
            df["div_proxy"] = df["DNA_Sequence_token_count"].fillna(0) / (df["Sequence_Length"].replace(0,1))
            df["div_proxy_log"] = safe_log1p(df["div_proxy"] * 1e3)

    # Frequency-encode categorical columns (simple)
    cand = ["Gene","gene__mut","Chromosome","Population","State","Mutation_Type","seq_len_bin"]
    for col in cand:
        if col in df.columns:
            vc = df[col].fillna("NA").astype(str).value_counts(normalize=True)
            df[f"{col}_freq"] = df[col].fillna("NA").astype(str).map(vc).fillna(0.0)

    # Fill / cast basic columns for modelling
    # Keep a conservative set of features (numeric + freq + logs)
    df.to_csv(OUT, index=False)
    print("Saved enhanced file:", OUT)
    new_cols = set(df.columns) - set(pd.read_csv(IN, nrows=1).columns)
    print("Added columns (sample):", list(new_cols)[:40])

if __name__ == "__main__":
    main()
