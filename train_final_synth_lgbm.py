# train_final_synth_lgbm.py
#
# Optimized LightGBM training on synthetic_genome_data.csv
# - Small hyperparameter search
# - 5-fold CV
# - Best threshold for max accuracy
# - Save final model + metrics

import pandas as pd
import numpy as np
import json
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score

DATA_FILE = "synthetic_genome_data.csv"
TARGET = "Pathogenic_Label"

MODEL_TXT = "./models/final_synth_lgbm_model.txt"
SUMMARY_JSON = "./modelsfinal_synth_lgbm_summary.json"
FI_CSV = "./modelsfinal_synth_lgbm_feature_importance.csv"

def get_data():
    df = pd.read_csv(DATA_FILE)
    y = df[TARGET].astype(int).values

    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c != TARGET
    ]

    cat_cols = ["Gene","Chromosome","Mutation_Type","Population","State","ClinVar_label"]
    cat_cols = [c for c in cat_cols if c in df.columns]

    X = df[numeric_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")

    print("Rows:", len(df))
    print("Numeric features:", len(numeric_cols))
    print("Categorical:", cat_cols)
    return X, y, numeric_cols + cat_cols, cat_cols

def get_param_grid():
    # chhota sa grid: teen configs
    base = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.03,
        feature_fraction=0.9,
        bagging_fraction=0.9,
        bagging_freq=5,
        min_data_in_leaf=20,
        lambda_l2=1.0,
        verbosity=-1,
    )
    grid = []
    # config 1: medium leaves, medium depth
    p1 = base.copy()
    p1.update(dict(num_leaves=32, max_depth=-1))
    grid.append(p1)

    # config 2: thoda zyada complex
    p2 = base.copy()
    p2.update(dict(num_leaves=64, max_depth=-1))
    grid.append(p2)

    # config 3: deeper leaves, but slightly smaller learning rate
    p3 = base.copy()
    p3.update(dict(num_leaves=96, max_depth=-1, learning_rate=0.02))
    grid.append(p3)

    return grid

def cv_for_params(X, y, cat_cols, params, num_boost_round=600, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    fold = 0

    for tr_idx, val_idx in skf.split(X, y):
        fold += 1
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols)
        dvalid = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_cols)

        print(f"  Fold {fold} training...")
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dtrain, dvalid]
        )
        preds = model.predict(X_val)
        oof[val_idx] = preds

    auc = roc_auc_score(y, oof)
    pr = average_precision_score(y, oof)
    acc_05 = accuracy_score(y, (oof >= 0.5).astype(int))

    # best threshold for accuracy
    thresholds = np.linspace(0.1, 0.9, 81)  # 0.1,0.11,...,0.9
    best_t, best_acc = 0.5, acc_05
    for t in thresholds:
        acc_t = accuracy_score(y, (oof >= t).astype(int))
        if acc_t > best_acc:
            best_acc = acc_t
            best_t = t

    return {
        "auc": auc,
        "pr_auc": pr,
        "acc_05": acc_05,
        "best_t": best_t,
        "best_acc": best_acc,
        "oof": oof,
    }

def main():
    X, y, feat_cols, cat_cols = get_data()
    param_grid = get_param_grid()

    print("\n=== Hyperparameter search start ===")
    all_results = []
    best_auc = -1.0
    best_idx = -1

    for i, params in enumerate(param_grid):
        print(f"\n>>> Config {i+1}/{len(param_grid)}: {params}")
        res = cv_for_params(X, y, cat_cols, params)
        print(f"  AUC={res['auc']:.4f}, PR-AUC={res['pr_auc']:.4f}, "
              f"Acc@0.5={res['acc_05']:.4f}, "
              f"Best_t={res['best_t']:.2f}, Best_acc={res['best_acc']:.4f}")

        all_results.append(res)
        if res["auc"] > best_auc:
            best_auc = res["auc"]
            best_idx = i

    print("\n=== Best config ===")
    best_params = param_grid[best_idx]
    best_res = all_results[best_idx]
    print("Params:", best_params)
    print(f"AUC={best_res['auc']:.4f}, PR-AUC={best_res['pr_auc']:.4f}")
    print(f"Acc@0.5={best_res['acc_05']:.4f}")
    print(f"Best_t={best_res['best_t']:.3f}, Best_acc={best_res['best_acc']:.4f}")

    # final model: train on full data with best params
    print("\nTraining final model on full data with best params...")
    dtrain_full = lgb.Dataset(X, label=y, categorical_feature=cat_cols)
    final_model = lgb.train(
        best_params,
        dtrain_full,
        num_boost_round=600
    )

    # save model
    final_model.save_model(MODEL_TXT)
    print("Saved final model to", MODEL_TXT)

    # feature importance
    fi = pd.DataFrame({
        "feature": feat_cols,
        "importance": final_model.feature_importance(importance_type="gain")
    }).sort_values("importance", ascending=False)
    fi.to_csv(FI_CSV, index=False)
    print("Saved feature importance to", FI_CSV)

    # summary json
    summary = {
        "best_params": best_params,
        "auc": float(best_res["auc"]),
        "pr_auc": float(best_res["pr_auc"]),
        "acc_05": float(best_res["acc_05"]),
        "best_threshold": float(best_res["best_t"]),
        "best_acc": float(best_res["best_acc"]),
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved summary to", SUMMARY_JSON)

if __name__ == "__main__":
    main()
