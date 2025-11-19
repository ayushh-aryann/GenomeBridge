"""
molecular_clock_section.py

Standalone molecular clock analysis for GenomeBridge.

- Uses:
    - synthetic_genome_data.csv (schema reference)
    - final_synth_lgbm_model.txt
- Reuses helper functions from partner_risk_calculator:
    - load_schema
    - load_model_and_meta
    - predict_variant_risks

Two main things:

1) compute_molecular_clock(parent1_df, parent2_df)
   - input: DataFrames with variant features + risk_prob
2) run_molecular_clock_for_parents(parents_dict)
   - input: same parents dict format as partner_risk_calculator
   - output: clock_info dict

Run demo:
    python molecular_clock_section.py
"""

from typing import Dict

import numpy as np
import pandas as pd

from partner_risk_calculator import (
    load_schema,
    load_model_and_meta,
    predict_variant_risks,
)


def _safe_col(df: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), default, dtype=float)
    return df[name].astype(float).fillna(default).values


def _compute_parent_mutation_load(df: pd.DataFrame) -> Dict[str, float]:
    """
    Rough mutation load measure using:
    - CADD_raw
    - REVEL
    - phyloP
    - GERP
    - risk_prob (model output)
    - gnomAD_AF (to down-weight common variants)
    """

    if df.empty:
        return {
            "variant_count": 0,
            "load_score": 0.0,
            "avg_harmful_score": 0.0,
        }

    cadd = _safe_col(df, "CADD_raw", 0.0)       # usually 0..40
    revel = _safe_col(df, "REVEL", 0.0)         # 0..1
    phylo = _safe_col(df, "phyloP", 0.0)        # -3..9
    gerp = _safe_col(df, "GERP", 0.0)           # -12..6
    af = _safe_col(df, "gnomAD_AF", 0.0)        # 0..1
    risk_prob = _safe_col(df, "risk_prob", 0.0) # model probability of pathogenic

    # Normalizations
    norm_cadd = np.clip((cadd - 5.0) / 25.0, 0.0, 1.0)          # >5 becomes harmful
    norm_revel = np.clip(revel, 0.0, 1.0)
    norm_phylo = np.clip(phylo / 6.0, 0.0, 1.0)                  # higher -> conserved
    norm_gerp = np.clip((gerp + 2.0) / 8.0, 0.0, 1.0)
    norm_risk = np.clip(risk_prob, 0.0, 1.0)

    # Common variants (high AF) are less harmful
    af_penalty = np.clip(af * 500.0, 0.0, 1.0)  # AF>0.002 treated as common-ish

    # Per-variant harmfulness score
    harmful = (
        0.30 * norm_cadd +
        0.25 * norm_revel +
        0.15 * norm_phylo +
        0.15 * norm_gerp +
        0.15 * norm_risk
    ) * (1.0 - 0.7 * af_penalty)

    avg_harm = float(np.mean(harmful))
    var_count = int(len(df))

    # Map avg harmfulness (~0..~1) to a 0..5 mutation load scale
    load_score = float(np.clip(avg_harm * 5.0, 0.0, 5.0))

    return {
        "variant_count": var_count,
        "load_score": load_score,
        "avg_harmful_score": avg_harm,
    }


def _genetic_distance(df1: pd.DataFrame, df2: pd.DataFrame) -> float:
    """
    Simple gene-level Jaccard distance between parents:
    1 - |intersection(G1,G2)| / |union(G1,G2)|
    """

    genes1 = set(df1["Gene"].astype(str).unique()) if "Gene" in df1.columns else set()
    genes2 = set(df2["Gene"].astype(str).unique()) if "Gene" in df2.columns else set()

    if not genes1 and not genes2:
        return 0.0

    union = genes1.union(genes2)
    inter = genes1.intersection(genes2)

    if not union:
        return 0.0

    jaccard_distance = 1.0 - (len(inter) / len(union))
    return float(np.clip(jaccard_distance, 0.0, 1.0))


def _clock_velocity(gen_dist: float, load1: float, load2: float) -> float:
    """
    Combine genetic distance & average mutation load into a 0..1 velocity.
    - gen_dist 0..1
    - load1/load2 0..5
    """
    avg_load = (load1 + load2) / 2.0  # 0..5
    # scale avg_load to 0..1
    load_component = np.clip(avg_load / 5.0, 0.0, 1.0)

    # Weight: 0.6 for mutation load, 0.4 for genetic distance
    vel = 0.6 * load_component + 0.4 * gen_dist
    return float(np.clip(vel, 0.0, 1.0))


def _clock_risk_category(vel: float) -> str:
    if vel < 0.25:
        return "LOW"
    elif vel < 0.55:
        return "MODERATE"
    else:
        return "HIGH"


def compute_molecular_clock(
    parent1_df: pd.DataFrame,
    parent2_df: pd.DataFrame
) -> Dict:
    """
    Main clock computation using per-variant data (with risk_prob).
    """

    # Mutation load per parent
    p1_load_info = _compute_parent_mutation_load(parent1_df)
    p2_load_info = _compute_parent_mutation_load(parent2_df)

    load1 = p1_load_info["load_score"]
    load2 = p2_load_info["load_score"]

    # Genetic distance between parents' mutated genes
    gen_dist = _genetic_distance(parent1_df, parent2_df)
    gen_dist_percent = gen_dist * 100.0

    # Clock velocity 0..1
    vel = _clock_velocity(gen_dist, load1, load2)
    risk_cat = _clock_risk_category(vel)

    # Expected new harmful mutations (very rough)
    base_min = 1.0
    base_max = 3.0
    extra = vel * 4.0  # up to +4 more if velocity high
    exp_min = int(round(base_min + 0.5 * extra))
    exp_max = int(round(base_max + extra))
    exp_min = max(0, exp_min)
    exp_max = max(exp_min, exp_max)

    mean_load = (load1 + load2) / 2.0

    # Explanation
    parts = []
    if risk_cat == "LOW":
        parts.append(
            "Molecular clock suggests a relatively slow accumulation of "
            "potentially harmful variants. Mutation load and genetic distance "
            "between the two parents are modest."
        )
    elif risk_cat == "MODERATE":
        parts.append(
            "Molecular clock indicates a moderate rate of mutation accumulation. "
            "Parents show either moderate mutation load, moderate divergence in "
            "affected genes, or both."
        )
    else:  # HIGH
        parts.append(
            "Molecular clock shows a relatively fast accumulation of potentially "
            "harmful variants. Either mutation load is high for one or both "
            "parents, or their affected gene sets are quite divergent."
        )

    parts.append(
        f"Genetic distance between parents (by mutated genes) is about "
        f"{gen_dist_percent:.1f}%. "
        f"Average mutation load is {mean_load:.2f} on a 0–5 scale. "
        f"Estimated new harmful mutations in the offspring are roughly "
        f"{exp_min}–{exp_max}."
    )

    explanation = " ".join(parts)

    return {
        "genetic_distance": gen_dist,
        "genetic_distance_percent": gen_dist_percent,
        "parent1_mutation_load": load1,
        "parent2_mutation_load": load2,
        "mean_mutation_load": mean_load,
        "clock_velocity": vel,
        "clock_risk_category": risk_cat,
        "expected_new_harmful_mutations_min": exp_min,
        "expected_new_harmful_mutations_max": exp_max,
        "clock_explanation": explanation,
        "parent1_variant_count": p1_load_info["variant_count"],
        "parent2_variant_count": p2_load_info["variant_count"],
    }


def run_molecular_clock_for_parents(parents: Dict) -> Dict:
    """
    High-level helper: same parents dict as partner_risk_calculator.

    parents = {
        "parent1": {
            "id": "Mother",
            "sex": "F",
            "variants": [...]
        },
        "parent2": {
            "id": "Father",
            "sex": "M",
            "variants": [...]
        }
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

    clock_info = compute_molecular_clock(df1, df2)
    return clock_info


# -------------------------------------------------------------------
# Demo
# -------------------------------------------------------------------
def demo_with_random_synthetic(n_variants_each: int = 8):
    """
    Demo: sample variants from synthetic_genome_data via partner_risk_calculator helpers.
    """
    import pandas as pd
    from partner_risk_calculator import SCHEMA_DATA_FILE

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

    clock = run_molecular_clock_for_parents(parents_dict)

    print("\n===== Molecular Clock Analysis (Standalone) =====")
    print(f"Genetic distance (mutated genes): {clock['genetic_distance_percent']:.1f}%")
    print(f"Parent1 mutation load: {clock['parent1_mutation_load']:.2f} / 5 "
          f"(variants={clock['parent1_variant_count']})")
    print(f"Parent2 mutation load: {clock['parent2_mutation_load']:.2f} / 5 "
          f"(variants={clock['parent2_variant_count']})")
    print(f"Clock velocity       : {clock['clock_velocity']:.2f} "
          f"({clock['clock_risk_category']})")
    print(f"Expected new harmful mutations in child: "
          f"{clock['expected_new_harmful_mutations_min']}–{clock['expected_new_harmful_mutations_max']}")
    print("Explanation:", clock["clock_explanation"])


if __name__ == "__main__":
    demo_with_random_synthetic(n_variants_each=8)
