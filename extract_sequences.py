import pandas as pd
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio import SeqIO
import os

# Load preprocessed dataset
df = pd.read_csv("processed_nlp_dataset.csv")

# Create folder for FASTA files
os.makedirs("sequences", exist_ok=True)

# Group sequences by gene and save FASTA
for gene, group in df.groupby("Gene"):
    records = []
    for idx, row in group.iterrows():
        seq = str(row["DNA_Sequence"]).replace(" ", "").upper()
        if set(seq) - set("ACGTN"):  # skip invalid sequences
            continue
        record_id = f"{row['Record_ID']}_{row['Mutation_Type']}"
        rec = SeqRecord(Seq(seq), id=record_id, description=f"Gene={gene}")
        records.append(rec)
    if records:
        fasta_path = os.path.join("sequences", f"{gene}.fasta")
        SeqIO.write(records, fasta_path, "fasta")
        print(f"[✔] Wrote {len(records)} sequences to {fasta_path}")
