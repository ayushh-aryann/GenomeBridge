"""
generate_synthetic_genomic_data.py

Updated synthetic dataset generator:

- Rows N = 20000 (pehle 5000)
- Stronger relation between bio-features and label
  (CADD, REVEL, AF, conservation etc. ka weight badhaya)
- Noise kam kiya (easier problem -> model ki accuracy badhne ka chance)

Output:
    synthetic_genome_data.csv

Run:
    python generate_synthetic_genomic_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import random

OUT = Path("synthetic_genome_data.csv")
N = 20000          # bigger dataset
RND = 42
np.random.seed(RND)
random.seed(RND)

GENES = [
    "BRCA1","BRCA2","TP53","CFTR","DMD","FBN1","APC","KRAS","MYH7","TTN",
    "COL1A1","GBA","G6PD","HBB","PAH","RB1","PTEN","MLH1","MSH2","NF1",
    "HTT","F8","F9","TSC1","TSC2","APP","SOD1","LRRK2","NRAS","BMPR2"
]
CHROMOSOMES = [str(i) for i in range(1,23)] + ["X","Y"]
MUT_TYPES = ["missense","nonsense","frameshift","synonymous",
             "splice_site","inframe_ins","inframe_del","deletion",
             "duplication","insertion","CNV","trisomy"]
POPULATIONS = ["EUR","AFR","EAS","SAS","AMR","OTH"]
STATES = ["CA","NY","TX","IN","KA","DL","WB","MH","GJ","RJ"]

def sample_af():
    # mostly rare variants
    r = np.random.rand()
    if r < 0.6:
        return 0.0
    if r < 0.9:
        return float(np.random.beta(0.5, 50))
    return float(np.random.beta(1, 20))

def sample_cadd():
    return float(np.clip(np.random.normal(loc=10, scale=6), 0, 40))

def sample_revel():
    return float(np.clip(np.random.beta(1.3, 3.0), 0, 1))

def sample_polyphen():
    return float(np.clip(np.random.beta(1.0, 3.0), 0, 1))

def sample_sift():
    # lower -> damaging
    return float(np.clip(np.random.beta(2.5, 1.5), 0, 1))

def sample_phylop():
    return float(np.clip(np.random.normal(loc=1.5, scale=2.0), -3.0, 9.0))

def sample_phast():
    return float(np.clip(np.random.beta(1.5, 3.0), 0, 1))

def sample_gerp():
    return float(np.clip(np.random.normal(loc=1.0, scale=2.5), -12.0, 6.0))

def sample_pli():
    return float(np.clip(np.random.beta(0.9, 3.0), 0, 1))

def sample_loeuf():
    return float(np.clip(np.random.normal(loc=1.5, scale=0.6), 0.2, 5.0))

def sample_protein_domain_overlap():
    return int(np.random.rand() < 0.3)

def sample_splice_effect(mutation_type):
    if mutation_type == "splice_site":
        return float(np.clip(np.random.normal(loc=0.85, scale=0.15), 0, 1))
    return float(np.clip(np.random.beta(0.7, 5.0), 0, 1))

def clinvar_label_from_score(score):
    if score >= 0.90:
        return "pathogenic"
    if score >= 0.75:
        return "likely_pathogenic"
    if score >= 0.45:
        return "uncertain"
    if score >= 0.20:
        return "likely_benign"
    return "benign"

rows = []
for i in range(N):
    gene = random.choice(GENES)
    chrom = random.choice(CHROMOSOMES)
    mut = random.choice(MUT_TYPES)
    pop = random.choice(POPULATIONS)
    state = random.choice(STATES)

    # basic sequence + meta
    seq_len = int(max(80, np.random.normal(loc=1500, scale=600)))
    est_age = float(np.clip(np.random.normal(loc=40, scale=15), 0, 100))

    dna_tok = max(1, int(np.random.poisson(lam=max(10, seq_len/120))))
    mut_tok = max(0, int(np.random.poisson(
        lam=4 if mut in ["missense","nonsense","frameshift"] else 1.5)))
    mut_detail_tok = max(0, int(np.random.poisson(lam=2)))
    gene_tok = max(1, int(np.random.poisson(lam=5)))
    disease_tok = max(0, int(np.random.poisson(lam=2.5)))
    record_id_tok = max(1, int(np.random.poisson(lam=2)))

    # functional scores
    af = sample_af()
    cadd = sample_cadd()
    revel = sample_revel()
    polyphen = sample_polyphen()
    sift = sample_sift()
    phylop = sample_phylop()
    phast = sample_phast()
    gerp = sample_gerp()
    pli = sample_pli()
    loeuf = sample_loeuf()
    prot_dom = sample_protein_domain_overlap()
    splice_eff = sample_splice_effect(mut)

    # some mutation types generally more risky
    mut_type_boost = 0.0
    if mut in ["nonsense","frameshift","splice_site","CNV","trisomy"]:
        mut_type_boost = 0.7
    elif mut in ["duplication","deletion","insertion","inframe_ins","inframe_del"]:
        mut_type_boost = 0.3

    # feature contributions (stronger weights)
    af_term      = -3.0 * np.log1p(1000 * af)        # rarer -> pathogenic
    cadd_term    = 0.06 * (cadd - 10)
    revel_term   = 1.5 * (revel - 0.2)
    poly_term    = 0.9 * (polyphen - 0.2)
    sift_term    = 1.3 * (0.5 - sift)
    cons_term    = 0.13 * phylop
    gerp_term    = 0.07 * gerp
    splice_term  = 1.4 * (splice_eff - 0.1)
    domain_term  = 0.8 * prot_dom
    pli_term     = 1.2 * (pli - 0.2)
    loeuf_term   = -0.25 * (loeuf - 1.0)
    disease_term = 0.01 * disease_tok

    raw = (
        -0.5               # baseline a bit easier
        + 1.2 * af_term
        + 1.3 * cadd_term
        + 1.4 * revel_term
        + 1.0 * poly_term
        + 1.2 * sift_term
        + 1.1 * cons_term
        + 0.9 * gerp_term
        + 1.3 * splice_term
        + 1.0 * domain_term
        + 1.1 * pli_term
        + 0.8 * loeuf_term
        + disease_term
        + mut_type_boost
    )

    prob = 1.0 / (1.0 + np.exp(-raw))
    # kam noise -> clearer learning problem
    noise = np.random.normal(scale=0.035)
    prob_noisy = np.clip(prob + noise, 0.0001, 0.9999)
    label = int(np.random.rand() < prob_noisy)
    clinvar = clinvar_label_from_score(prob_noisy)

    row = {
        "Record_ID": f"synt_{i:06d}",
        "Gene": gene,
        "Chromosome": chrom,
        "Mutation_Type": mut,
        "Population": pop,
        "State": state,
        "Sequence_Length": seq_len,
        "Estimated_Age": round(est_age, 2),
        "DNA_Sequence_token_count": dna_tok,
        "Mutation_Type_token_count": mut_tok,
        "Mutation_Detail_token_count": mut_detail_tok,
        "Gene_token_count": gene_tok,
        "Disease_token_count": disease_tok,
        "Record_ID_token_count": record_id_tok,
        "gnomAD_AF": round(float(af), 8),
        "ClinVar_label": clinvar,
        "CADD_raw": round(float(cadd), 3),
        "REVEL": round(float(revel), 3),
        "PolyPhen": round(float(polyphen), 3),
        "SIFT": round(float(sift), 3),
        "phyloP": round(float(phylop), 3),
        "phastCons": round(float(phast), 3),
        "GERP": round(float(gerp), 3),
        "pLI": round(float(pli), 3),
        "LOEUF": round(float(loeuf), 3),
        "Protein_domain_overlap": prot_dom,
        "Splice_site_effect": round(float(splice_eff), 3),
        "Pathogenic_score_prob": round(float(prob_noisy), 4),
        "Pathogenic_Label": label,
    }
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(f"Saved: {OUT}  rows={len(df)}")
print("Label counts:\n", df["Pathogenic_Label"].value_counts())
