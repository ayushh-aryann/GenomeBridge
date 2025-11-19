import os
import pandas as pd
from Bio import AlignIO
from Bio.Phylo.TreeConstruction import DistanceCalculator

input_dir = "alignments"
output_dir = "distances"
os.makedirs(output_dir, exist_ok=True)

# Use "identity" model (fraction of identical sites) to calculate distances
calculator = DistanceCalculator("identity")

for aligned_file in os.listdir(input_dir):
    if not aligned_file.endswith("_aligned.fasta"):
        continue

    # Load alignment
    alignment_path = os.path.join(input_dir, aligned_file)
    alignment = AlignIO.read(alignment_path, "fasta")

    # Compute distance matrix
    dm = calculator.get_distance(alignment)

    # Convert to DataFrame
    df = pd.DataFrame(dm.matrix, index=dm.names, columns=dm.names)

    # Save as CSV
    gene_name = aligned_file.replace("_aligned.fasta", "")
    output_path = os.path.join(output_dir, f"{gene_name}_distance_matrix.csv")
    df.to_csv(output_path)

    print(f"[✔] Distance matrix saved for {gene_name} → {output_path}")
