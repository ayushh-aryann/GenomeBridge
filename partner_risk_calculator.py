"""
partner_risk_calculator.py

- Uses synthetic_genome_data.csv as schema reference
- Uses final_synth_lgbm_model.txt (trained by train_final_synth_lgbm.py)
- Input: Python dict (JSON-compatible) with parent1 & parent2 variants
- Output: offspring risk per gene + overall compatibility score + summary
  including:
    - which disease each gene is associated with
    - a human-readable explanation ("risk_reason")

Run demo:
    python partner_risk_calculator.py

In your own code:
    from partner_risk_calculator import calculate_partner_risk
    result = calculate_partner_risk(parents_dict)
"""

import json
from typing import Dict, List

import numpy as np
import pandas as pd
import lightgbm as lgb

# -------------------------------------------------------------------
# Files
# -------------------------------------------------------------------
SCHEMA_DATA_FILE = "synthetic_genome_data.csv"
MODEL_FILE = "./models/final_synth_lgbm_model.txt"
SUMMARY_FILE = "./models/final_synth_lgbm_summary.json"
TARGET_COL = "Pathogenic_Label"

# -------------------------------------------------------------------
# Inheritance + Disease mapping
# -------------------------------------------------------------------
# Inheritance mode for some well-known genes
# AD = autosomal dominant, AR = autosomal recessive, XL = X-linked
GENE_INHERITANCE = {
    # autosomal dominant
    "BRCA1": "AD", "BRCA2": "AD", "TP53": "AD", "NF1": "AD",
    "PTEN": "AD", "APC": "AD", "MYH7": "AD", "TTN": "AD",
    "APP": "AD", "PSEN1": "AD", "PSEN2": "AD",

    # autosomal recessive
    "CFTR": "AR", "PAH": "AR", "GBA": "AR", "TSC1": "AR",
    "TSC2": "AR", "DMD": "AR", "HBB": "AR",

    # X-linked
    "F8": "XL", "F9": "XL", "G6PD": "XL", "RPGR": "XL",
}

DEFAULT_INHERITANCE_MODE = "AD"

# Rough gene → disease mapping (you can expand this later)
GENE_DISEASE = {
    "BRCA1": "Hereditary breast & ovarian cancer",
    "BRCA2": "Hereditary breast & ovarian cancer",
    "TP53": "Li-Fraumeni syndrome / multiple cancers",
    "NF1": "Neurofibromatosis type 1",
    "PTEN": "PTEN hamartoma tumor syndrome",
    "APC": "Familial adenomatous polyposis / colorectal cancer",
    "MYH7": "Cardiomyopathy (HCM/DCM)",
    "TTN": "Dilated cardiomyopathy, titin-related",
    "APP": "Early-onset Alzheimer’s disease",
    "PSEN1": "Early-onset Alzheimer’s disease",
    "PSEN2": "Early-onset Alzheimer’s disease",
    "CFTR": "Cystic fibrosis",
    "PAH": "Phenylketonuria (PKU)",
    "GBA": "Gaucher disease / Parkinson’s risk",
    "TSC1": "Tuberous sclerosis complex",
    "TSC2": "Tuberous sclerosis complex",
    "DMD": "Duchenne/Becker muscular dystrophy",
    "HBB": "Beta-thalassemia / sickle-cell disease",
    "F8": "Hemophilia A",
    "F9": "Hemophilia B",
    "G6PD": "G6PD deficiency",
    "RPGR": "X-linked retinitis pigmentosa",
}

DEFAULT_DISEASE = "Multiple/unspecified inherited disorders"


# -------------------------------------------------------------------
# Helpers: schema + model loading
# -------------------------------------------------------------------
def load_schema():
    df = pd.read_csv(SCHEMA_DATA_FILE)

    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c != TARGET_COL
    ]

    cat_cols = ["Gene", "Chromosome", "Mutation_Type",
                "Population", "State", "ClinVar_label"]
    cat_cols = [c for c in cat_cols if c in df.columns]

    num_fill = {c: float(df[c].median()) for c in numeric_cols}
    cat_fill = {}
    for c in cat_cols:
        mode_vals = df[c].mode(dropna=True)
        cat_fill[c] = str(mode_vals.iloc[0]) if not mode_vals.empty else "UNK"

    return {
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "num_fill": num_fill,
        "cat_fill": cat_fill,
    }


def load_model_and_meta():
    model = lgb.Booster(model_file=MODEL_FILE)
    try:
        with open(SUMMARY_FILE, "r") as f:
            meta = json.load(f)
        best_t = float(meta.get("best_threshold", 0.5))
    except FileNotFoundError:
        best_t = 0.5
        meta = {}
    return model, best_t, meta


# -------------------------------------------------------------------
# Converting variants to DataFrame + prediction
# -------------------------------------------------------------------
def variants_to_dataframe(variants: List[Dict], schema: Dict) -> pd.DataFrame:
    numeric_cols = schema["numeric_cols"]
    cat_cols = schema["cat_cols"]

    df = pd.DataFrame(variants)

    for c in numeric_cols:
        if c not in df.columns:
            df[c] = np.nan
    for c in cat_cols:
        if c not in df.columns:
            df[c] = np.nan

    df = df[numeric_cols + cat_cols].copy()

    for c, val in schema["num_fill"].items():
        df[c] = df[c].astype(float).fillna(val)
    for c, val in schema["cat_fill"].items():
        df[c] = df[c].astype(str).fillna(val)

    for c in cat_cols:
        df[c] = df[c].astype("category")

    return df


def predict_variant_risks(
    variants: List[Dict],
    model: lgb.Booster,
    schema: Dict
) -> pd.DataFrame:
    df = variants_to_dataframe(variants, schema)
    feature_cols = schema["numeric_cols"] + schema["cat_cols"]
    probs = model.predict(df[feature_cols])
    df_out = df.copy()
    df_out["risk_prob"] = probs
    return df_out


# -------------------------------------------------------------------
# Gene-level + offspring risk calculation
# -------------------------------------------------------------------
def gene_level_parent_risk(df_variants: pd.DataFrame) -> pd.Series:
    if df_variants.empty:
        return pd.Series(dtype=float)

    grouped = df_variants.groupby("Gene")["risk_prob"]
    probs = {}

    for gene, p in grouped:
        p = np.clip(p.values, 0.0, 1.0)
        no_path = np.prod(1.0 - p)
        probs[gene] = 1.0 - no_path

    return pd.Series(probs)


def inheritance_mode_for_gene(gene: str) -> str:
    return GENE_INHERITANCE.get(gene.upper(), DEFAULT_INHERITANCE_MODE)


def disease_for_gene(gene: str) -> str:
    return GENE_DISEASE.get(gene.upper(), DEFAULT_DISEASE)


def gene_offspring_risk(pa: float, pb: float, gene: str) -> float:
    mode = inheritance_mode_for_gene(gene)
    pa = float(np.clip(pa, 0.0, 1.0))
    pb = float(np.clip(pb, 0.0, 1.0))

    if mode == "AR":
        # child affected ~ 25% if both carriers
        return 0.25 * pa * pb
    elif mode == "XL":
        # simplified: average risk based on either parent being carrier
        return 0.25 * (pa + pb)
    else:  # AD / default
        at_least_one = 1.0 - (1.0 - pa) * (1.0 - pb)
        return 0.5 * at_least_one


def build_risk_reason(gene: str, mode: str, pa: float, pb: float, child_r: float) -> str:
    """
    Short human explanation: "kyu risk aa raha hai?"
    """
    pa, pb, child_r = float(pa), float(pb), float(child_r)
    high_pa = pa >= 0.6
    high_pb = pb >= 0.6
    med_pa = 0.3 <= pa < 0.6
    med_pb = 0.3 <= pb < 0.6

    disease = disease_for_gene(gene)

    if mode == "AR":
        if high_pa and high_pb:
            return (
                f"Both parents look like strong carriers for this autosomal "
                f"recessive gene. If both pass the variant, the child can "
                f"develop {disease} (classic 25% AR risk)."
            )
        elif (high_pa and med_pb) or (high_pb and med_pa):
            return (
                f"One parent is a strong carrier and the other has moderate "
                f"carrier probability for this AR gene, so child risk for "
                f"{disease} is elevated."
            )
        else:
            return (
                f"At least one parent may be a carrier for this AR gene "
                f"related to {disease}, but combined carrier probability "
                f"is only moderate."
            )

    if mode == "XL":
        if high_pa or high_pb:
            return (
                f"An X-linked variant with high pathogenic probability is "
                f"present in at least one parent. Depending on child sex, "
                f"this can lead to {disease}."
            )
        else:
            return (
                f"An X-linked variant with moderate predicted impact could "
                f"increase risk of {disease}, especially in male offspring."
            )

    # AD or default
    if high_pa and high_pb:
        return (
            f"Both parents carry high-risk variants in this autosomal "
            f"dominant gene. Passing just one copy can lead to {disease}, "
            f"so offspring risk is high."
        )
    elif high_pa or high_pb:
        which = "mother" if high_pa and not high_pb else "father" if high_pb and not high_pa else "at least one parent"
        return (
            f"{which.capitalize()} carries a strong likely-pathogenic variant "
            f"in an autosomal dominant gene associated with {disease}. "
            f"Child has roughly a 50% chance to inherit a risky allele."
        )
    elif med_pa or med_pb:
        return (
            f"One or both parents have moderate probability of a damaging "
            f"variant in this AD gene linked to {disease}. Risk is not very "
            f"high but above background."
        )
    else:
        return (
            f"Small but non-zero predicted risk from variants in this gene "
            f"linked to {disease}."
        )


def combine_parents_to_offspring(
    pa_gene: pd.Series,
    pb_gene: pd.Series
) -> pd.DataFrame:
    genes = sorted(set(pa_gene.index).union(set(pb_gene.index)))
    rows = []
    for g in genes:
        pa = float(pa_gene.get(g, 0.0))
        pb = float(pb_gene.get(g, 0.0))
        mode = inheritance_mode_for_gene(g)
        child_r = gene_offspring_risk(pa, pb, g)
        disease = disease_for_gene(g)
        reason = build_risk_reason(g, mode, pa, pb, child_r)
        rows.append({
            "Gene": g,
            "disease": disease,
            "inheritance_mode": mode,
            "parentA_risk": pa,
            "parentB_risk": pb,
            "offspring_gene_risk": child_r,
            "risk_reason": reason,
        })

    df = pd.DataFrame(rows).sort_values("offspring_gene_risk", ascending=False)
    return df


def overall_offspring_risk(gene_df: pd.DataFrame) -> float:
    if gene_df.empty:
        return 0.0
    r = np.clip(gene_df["offspring_gene_risk"].values, 0.0, 1.0)
    no_any = np.prod(1.0 - r)
    return float(1.0 - no_any)


def risk_category(p: float) -> str:
    if p < 0.15:
        return "LOW"
    elif p < 0.40:
        return "MODERATE"
    else:
        return "HIGH"


# -------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------
def calculate_partner_risk(parents: Dict) -> Dict:
    """
    parents = {
        "parent1": {
            "id": "Mother",
            "sex": "F",
            "variants": [ {...}, {...}, ... ]
        },
        "parent2": { ... }
    }
    """
    schema = load_schema()
    model, best_t, meta = load_model_and_meta()

    p1 = parents["parent1"]
    p2 = parents["parent2"]

    v1 = p1.get("variants", [])
    v2 = p2.get("variants", [])

    df1 = predict_variant_risks(v1, model, schema)
    df2 = predict_variant_risks(v2, model, schema)

    pa_gene = gene_level_parent_risk(df1)
    pb_gene = gene_level_parent_risk(df2)

    gene_df = combine_parents_to_offspring(pa_gene, pb_gene)

    child_risk = overall_offspring_risk(gene_df)
    compat_score = (1.0 - child_risk) * 100.0
    cat = risk_category(child_risk)

    top_genes = gene_df.head(10).to_dict(orient="records")

    result = {
        "parent1_id": p1.get("id", "parent1"),
        "parent2_id": p2.get("id", "parent2"),
        "overall_child_risk": child_risk,
        "overall_child_risk_percent": child_risk * 100.0,
        "risk_category": cat,
        "compatibility_score": compat_score,
        "best_threshold_from_cv": best_t,
        "model_meta": meta,
        "top_risk_genes": top_genes,
        "gene_risk_table": gene_df.to_dict(orient="records"),
    }
    return result


# -------------------------------------------------------------------
# Demo
# -------------------------------------------------------------------
def demo_with_random_synthetic(n_variants_each: int = 40):
    df = pd.read_csv(SCHEMA_DATA_FILE)
    df = df.sample(frac=1.0, random_state=123).reset_index(drop=True)

    parent1_variants = df.head(n_variants_each).to_dict(orient="records")
    parent2_variants = df.iloc[n_variants_each:2 * n_variants_each] \
                           .to_dict(orient="records")

    parents_dict = {
        "parent1": {
            "id": "Parent_A",
            "sex": "F",
            "variants": parent1_variants,
        },
        "parent2": {
            "id": "Parent_B",
            "sex": "M",
            "variants": parent2_variants,
        }
    }

    result = calculate_partner_risk(parents_dict)

    print("\n===== GenomeBridge Partner Risk Demo =====")
    print(f"Parent1: {result['parent1_id']}, Parent2: {result['parent2_id']}")
    print(f"Overall child risk: {result['overall_child_risk_percent']:.2f}%")
    print(f"Risk category     : {result['risk_category']}")
    print(f"Compatibility     : {result['compatibility_score']:.2f} / 100\n")

    print("Top 5 high-risk genes for offspring:")
    for row in result["top_risk_genes"][:5]:
        print(
            f"Gene {row['Gene']:>6} ({row['disease']}) | mode={row['inheritance_mode']:<2} | "
            f"parentA={row['parentA_risk']:.3f} | parentB={row['parentB_risk']:.3f} | "
            f"child={row['offspring_gene_risk']:.3f}"
        )
        print("  Reason:", row["risk_reason"])
        print()

if __name__ == "__main__":
    # for more realistic demo, reduce variants per parent e.g. 5–10
    demo_with_random_synthetic(n_variants_each=8)
