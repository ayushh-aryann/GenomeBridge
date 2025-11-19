# lgbm_on_enhanced.py
# Fully compatible with old LightGBM versions (no verbose_eval, no early stopping)

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
import lightgbm as lgb

IN = "enhanced_real.csv"
TARGET = "Pathogenic_Label"
OUT_SUM = "lgbm_enhanced_summary.json"
OUT_FI = "lgbm_feature_importance_enhanced.csv"

EXCLUDE_PREFIX = ["Record_ID"]

def main():
    print("Loading", IN)
    df = pd.read_csv(IN)

    if TARGET not in df.columns:
        raise SystemExit("Missing target Pathogenic_Label")

    y = df[TARGET].astype(int).values

    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c != TARGET
        and not any(c.startswith(pref) for pref in EXCLUDE_PREFIX)
    ]

    cat_cols = [
        c for c in ["Gene", "Mutation_Type", "Chromosome", "Population",
                    "State", "seq_len_bin", "gene__mut"]
        if c in df.columns
    ]

    print("Numeric features:", len(numeric_cols))
    print("Categorical:", cat_cols)

    X = df[numeric_cols + cat_cols].copy()

    # Make categorical dtype
    for c in cat_cols:
        X[c] = X[c].astype("category")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(df))
    feature_imp = pd.DataFrame({"feature": X.columns, "importance": 0.0})

    fold = 0
    for tr_idx, val_idx in skf.split(X, y):
        fold += 1
        print(f"\n==== Fold {fold} ====")

        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols)
        dvalid = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_cols)

        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 64,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 5,
            "min_data_in_leaf": 20,
            "lambda_l2": 1.0,
            "verbosity": -1,
        }

        # Basic training loop
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=300,  # fixed 300 trees
            valid_sets=[dtrain, dvalid]  # old LGBM ignores validity outputs safely
        )

        preds = model.predict(X_val)
        oof[val_idx] = preds

        auc = roc_auc_score(y_val, preds)
        ap = average_precision_score(y_val, preds)
        acc = accuracy_score(y_val, (preds >= 0.5).astype(int))

        print(f"Fold AUC={auc:.4f}  AP={ap:.4f}  Acc@0.5={acc:.4f}")

        feature_imp["importance"] += model.feature_importance(importance_type="gain")

    # Overall OOF metrics
    roc = roc_auc_score(y, oof)
    pr = average_precision_score(y, oof)
    acc = accuracy_score(y, (oof >= 0.5).astype(int))

    print("\n==== FINAL OOF METRICS ====")
    print("AUC:", roc)
    print("PR AUC:", pr)
    print("Accuracy@0.5:", acc)

    feature_imp["importance"] /= 5.0
    feature_imp = feature_imp.sort_values("importance", ascending=False)
    feature_imp.to_csv(OUT_FI, index=False)

    summary = {
        "roc_auc": float(roc),
        "pr_auc": float(pr),
        "acc": float(acc)
    }
    with open(OUT_SUM, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved:", OUT_SUM)
    print("Saved feature importance:", OUT_FI)

if __name__ == "__main__":
    main()
