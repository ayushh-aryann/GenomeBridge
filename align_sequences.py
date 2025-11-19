import os
import subprocess

input_dir = "sequences"
output_dir = "alignments"
os.makedirs(output_dir, exist_ok=True)

# Path to clustalo.exe
clustal_path = "tools\\clustal-omega-1.2.2-win64\\clustalo.exe"

for fasta in os.listdir(input_dir):
    if not fasta.endswith(".fasta"):
        continue
    
    input_path = os.path.join(input_dir, fasta)
    output_path = os.path.join(output_dir, fasta.replace(".fasta", "_aligned.fasta"))

    print(f"[⏳] Aligning {fasta} using Clustal Omega...")
    cmd = f"\"{clustal_path}\" -i \"{input_path}\" -o \"{output_path}\" --force --auto"
    subprocess.run(cmd, shell=True)
    print(f"[✔] Aligned {fasta} → {output_path}")
