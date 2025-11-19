from partner_risk_calculator import calculate_partner_risk

parents = {
    "parent1": {
        "id": "Mother",
        "sex": "F",
        "variants": [
            {
                "Gene": "BRCA1",
                "Chromosome": "17",
                "Mutation_Type": "missense",
                "gnomAD_AF": 0.00012,
                "CADD_raw": 23.4,
                "REVEL": 0.88,
                "PolyPhen": 0.92,
                "SIFT": 0.01,
                "phyloP": 4.9,
                "phastCons": 0.95,
                "GERP": 5.2,
                "pLI": 0.98,
                "LOEUF": 0.3,
                "Protein_domain_overlap": 1,
                "Splice_site_effect": 0.1,
                "ClinVar_label": "pathogenic",
            },
        ],
    },
    "parent2": {
        "id": "Father",
        "sex": "M",
        "variants": [
            {
                "Gene": "BRCA1",
                "Chromosome": "17",
                "Mutation_Type": "missense",
                "gnomAD_AF": 0.0005,
                "CADD_raw": 15.0,
                "REVEL": 0.40,
                "PolyPhen": 0.50,
                "SIFT": 0.20,
                "phyloP": 1.2,
                "phastCons": 0.50,
                "GERP": 1.0,
                "pLI": 0.90,
                "LOEUF": 0.6,
                "Protein_domain_overlap": 0,
                "Splice_site_effect": 0.05,
                "ClinVar_label": "likely_benign",
            },
        ],
    },
}

result = calculate_partner_risk(parents)

print("Overall child risk: {:.2f}%".format(result["overall_child_risk_percent"]))
print("Risk category      :", result["risk_category"])
print("Compatibility      : {:.2f}/100".format(result["compatibility_score"]))

print("\nTop risk genes:")
for row in result["top_risk_genes"][:3]:
    print(f"- {row['Gene']} → {row['disease']}")
    print(f"  Offspring gene risk: {row['offspring_gene_risk']:.3f}")
    print(f"  Explanation       : {row['risk_reason']}\n")
