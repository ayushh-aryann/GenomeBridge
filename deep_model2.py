"""
Deep learning classifier for GenomeBridge — Optimized & Version-Tolerant (TF/Keras)

- Loads processed_with_divergence_augmented.csv
- Embeds categorical columns (Gene, Chromosome, Mutation_Type, Population, State)
- Scales numeric columns (StandardScaler saved to disk)
- Residual MLP (Dense + BN + Dropout) with L2 regularization
- AdamW (robust import helper for TF 2.11–2.15 and Keras 3) or Adam fallback
- Cosine LR with warmup (callback) or ReduceLROnPlateau fallback
- EarlyStopping + class weights (optional)
- Optional Focal Loss or Label Smoothing
- Best-threshold search (F1) + Temperature scaling for calibrated probs
- Saves: best_model.h5, final_model.h5, scaler, cat_maps, metrics.json, temperature.json, plots

Run examples:
  python deep_model2.py --epochs 60 --batch_size 64 --cosine
  python deep_model2.py --focal --alpha 0.25 --gamma 2.0 --class_weights
  python deep_model2.py --label_smoothing 0.05
"""

import os
import json
import math
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score, average_precision_score, f1_score
)

# ---------------- TensorFlow / Keras (version-tolerant) ----------------
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers

def try_set_mixed_precision():
    # Works for tf.keras and keras 3
    try:
        from tensorflow.keras import mixed_precision as _mp
        _mp.set_global_policy("mixed_float16")
        return True
    except Exception:
        try:
            from keras import mixed_precision as _mp  # Keras 3 path
            _mp.set_global_policy("mixed_float16")
            return True
        except Exception:
            return False

def get_adamw(lr, weight_decay):
    """
    Robust AdamW import across TF/Keras versions.
    Order:
      1) tensorflow.keras.optimizers.AdamW      (TF >= 2.12/2.13/2.15)
      2) tensorflow.keras.optimizers.experimental.AdamW (TF 2.11)
      3) keras.optimizers.AdamW                 (Keras 3)
      4) Fallback: Adam
    """
    try:
        from tensorflow.keras.optimizers import AdamW as TFAdamW
        return TFAdamW(learning_rate=lr, weight_decay=weight_decay)
    except Exception:
        pass
    try:
        from tensorflow.keras.optimizers.experimental import AdamW as TFExpAdamW
        return TFExpAdamW(learning_rate=lr, weight_decay=weight_decay)
    except Exception:
        pass
    try:
        from keras.optimizers import AdamW as KerasAdamW
        return KerasAdamW(learning_rate=lr, weight_decay=weight_decay)
    except Exception:
        pass
    from tensorflow.keras.optimizers import Adam
    return Adam(learning_rate=lr)

# =========================
# Paths / Config
# =========================
DATA_FILE = "processed_with_divergence_augmented.csv"
OUT_DIR   = Path("dl_artifacts")
FIG_DIR   = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CAT_CANDIDATES = ["Gene", "Chromosome", "Mutation_Type", "Population", "State"]
TARGET_COL     = "Pathogenic_Label"

# =========================
# Utilities
# =========================
def set_seed(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)

def fill_and_split(df: pd.DataFrame):
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column '{TARGET_COL}' in dataset.")
    use_cols = [
        c for c in df.columns
        if c != TARGET_COL and not c.endswith("_lemmas") and not c.endswith("_entities")
    ]
    df = df[use_cols + [TARGET_COL]].copy()

    cat_cols = [c for c in CAT_CANDIDATES if c in df.columns]
    num_cols = [c for c in df.columns if c not in cat_cols + [TARGET_COL] and pd.api.types.is_numeric_dtype(df[c])]

    for c in cat_cols:
        df[c] = df[c].fillna("Unknown").astype(str)
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())

    X_cat = df[cat_cols].copy()
    X_num = df[num_cols].copy()
    y     = df[TARGET_COL].astype(int).values
    return X_cat, X_num, y, cat_cols, num_cols

def build_label_maps(X_cat: pd.DataFrame):
    maps = {}
    for col in X_cat.columns:
        vals = sorted(X_cat[col].astype(str).unique().tolist())
        maps[col] = {v: i + 1 for i, v in enumerate(vals)}  # 0 reserved
    return maps

def cat_to_ids(X_cat: pd.DataFrame, maps: dict):
    out = {}
    for col in X_cat.columns:
        m = maps[col]
        out[col] = X_cat[col].astype(str).map(lambda v: m.get(v, 0)).astype("int32").values
    return out

def class_weights_from_y(y):
    cnt = Counter(y)
    total = len(y)
    return {0: total / (2.0 * cnt.get(0, 1)), 1: total / (2.0 * cnt.get(1, 1))}

def embedding_dim(n_unique: int):
    return int(min(64, max(8, round((n_unique ** 0.25) * 8))))

def best_threshold(y_true, y_prob):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        f1 = f1_score(y_true, (y_prob >= t).astype(int))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1

def temperature_scale(y_prob, y_true):
    p = np.clip(np.asarray(y_prob), 1e-6, 1 - 1e-6)
    y = np.asarray(y_true).astype(np.float32)
    def nll(T):
        logit = np.log(p / (1 - p))
        p_t = 1.0 / (1.0 + np.exp(-logit / T))
        eps = 1e-9
        return -np.mean(y * np.log(p_t + eps) + (1 - y) * np.log(1 - p_t + eps))
    Ts = np.linspace(0.5, 5.0, 91)
    vals = [nll(T) for T in Ts]
    return float(Ts[int(np.argmin(vals))])

# =========================
# Losses
# =========================
def make_loss(label_smoothing: float = 0.0, focal: bool = False, alpha: float = 0.25, gamma: float = 2.0):
    if focal:
        def focal_loss(y_true, y_pred):
            y_true = tf.cast(y_true, tf.float32)
            y_pred = tf.clip_by_value(y_pred, 1e-6, 1 - 1e-6)
            pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1 - y_pred)
            w = tf.where(tf.equal(y_true, 1.0), alpha, 1 - alpha)
            return tf.reduce_mean(-w * tf.pow(1.0 - pt, gamma) * tf.math.log(pt))
        return focal_loss
    return tf.keras.losses.BinaryCrossentropy(label_smoothing=label_smoothing)

# =========================
# Model
# =========================
def DenseBlock(x, units, dropout=0.35, l2=1e-5, name_prefix="blk"):
    x_in = x
    x = layers.Dense(units, kernel_regularizer=regularizers.l2(l2), name=f"{name_prefix}_fc")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu")(x)
    x = layers.Dropout(dropout, name=f"{name_prefix}_drop")(x)
    if x_in.shape[-1] == x.shape[-1]:
        x = layers.Add(name=f"{name_prefix}_res")([x_in, x])
    return x

def build_model(cat_info, num_dim, hidden=3, base_units=256, dropout=0.35, emb_dropout=0.05, l2=1e-5):
    cat_inputs, cat_embeds = [], []
    for name, n_tok, emb_dim in cat_info:
        inp = layers.Input(shape=(1,), name=f"{name}_in")
        emb = layers.Embedding(input_dim=n_tok, output_dim=emb_dim,
                               embeddings_regularizer=regularizers.l2(l2),
                               name=f"{name}_emb")(inp)
        emb = layers.Reshape((emb_dim,))(emb)
        emb = layers.Dropout(emb_dropout, name=f"{name}_emb_drop")(emb)
        cat_inputs.append(inp); cat_embeds.append(emb)

    num_inp = layers.Input(shape=(num_dim,), name="num_in")
    num_branch = layers.BatchNormalization(name="num_bn")(num_inp)

    x = layers.Concatenate(name="concat")([num_branch] + cat_embeds) if cat_embeds else num_branch

    units = base_units
    for i in range(hidden):
        x = DenseBlock(x, units=units, dropout=dropout, l2=l2, name_prefix=f"blk{i+1}")
        units = max(64, units // 2)

    out = layers.Dense(1, activation="sigmoid", name="out")(x)
    return models.Model(inputs=cat_inputs + [num_inp], outputs=out)

# =========================
# Training
# =========================
def main(args):
    set_seed(args.seed)
    if args.mixed_precision:
        try_set_mixed_precision()

    # ---- Load data
    df = pd.read_csv(DATA_FILE)
    X_cat, X_num, y, cat_cols, num_cols = fill_and_split(df)

    print(f"✅ Rows: {len(df)}")
    print(f"Categorical: {cat_cols}")
    print(f"Numeric    : {num_cols}")

    # Categorical mappings
    cat_maps = build_label_maps(X_cat)
    cat_ids  = cat_to_ids(X_cat, cat_maps)

    # Embedding info
    cat_info = []
    for c in cat_cols:
        max_id = max(cat_maps[c].values()) if len(cat_maps[c]) else 0
        n_tok  = max_id + 1
        cat_info.append((c, n_tok, embedding_dim(n_tok)))

    # Scale numeric
    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(X_num.values.astype("float32"))

    # Split
    idx = np.arange(len(y))
    idx_train, idx_val = train_test_split(idx, test_size=args.val_size, random_state=args.seed, stratify=y)

    X_train_list = [cat_ids[c][idx_train] for c in cat_cols] + [X_num_scaled[idx_train]]
    X_val_list   = [cat_ids[c][idx_val]   for c in cat_cols] + [X_num_scaled[idx_val]]
    y_train, y_val = y[idx_train], y[idx_val]

    # ---- Model
    model = build_model(
        cat_info, num_dim=X_num_scaled.shape[1],
        hidden=args.hidden, base_units=args.units,
        dropout=args.dropout, emb_dropout=args.emb_dropout, l2=args.l2
    )
    opt = get_adamw(lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = make_loss(label_smoothing=args.label_smoothing, focal=args.focal, alpha=args.alpha, gamma=args.gamma)

    model.compile(
        optimizer=opt,
        loss=loss_fn,
        metrics=[tf.keras.metrics.AUC(name="auc_roc", curve="ROC"),
                 tf.keras.metrics.AUC(name="auc_pr",  curve="PR")]
    )
    model.summary()

    # ---- LR schedule
    cb_list = []
    if args.cosine:
        steps_per_epoch = max(1, math.ceil(len(idx_train) / args.batch_size))
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = int(total_steps * args.warmup_ratio)

        class WarmupCosine(callbacks.Callback):
            def __init__(self, base_lr, total_steps, warmup_steps, min_lr):
                super().__init__()
                self.base_lr = base_lr; self.total_steps = total_steps
                self.warmup_steps = warmup_steps; self.min_lr = min_lr
                self.step = 0
            def on_train_batch_begin(self, batch, logs=None):
                self.step += 1
                if self.step <= self.warmup_steps:
                    lr = self.base_lr * self.step / max(1, self.warmup_steps)
                else:
                    prog = (self.step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
                    lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * prog))
                tf.keras.backend.set_value(self.model.optimizer.learning_rate, lr)

        cb_list.append(WarmupCosine(args.lr, total_steps, warmup_steps, args.min_lr))
    else:
        cb_list.append(callbacks.ReduceLROnPlateau(monitor="val_auc_pr", factor=0.5, patience=5, min_lr=args.min_lr, mode="max"))

    # ---- Early stopping & checkpoint
    ckpt_path = OUT_DIR / "best_model.h5"
    cb_list.extend([
        callbacks.EarlyStopping(monitor="val_auc_pr", patience=args.patience, mode="max", restore_best_weights=True),
        callbacks.ModelCheckpoint(filepath=str(ckpt_path), monitor="val_auc_pr", mode="max",
                                  save_best_only=True, save_weights_only=False)
    ])

    # ---- Class weights
    class_weights = class_weights_from_y(y_train) if args.class_weights else None

    # ---- Train
    hist = model.fit(
        X_train_list, y_train,
        validation_data=(X_val_list, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=cb_list,
        class_weight=class_weights,
        verbose=1,
        shuffle=True,
    )

    # Save final model
    model.save(OUT_DIR / "final_model.h5")

    # ---- Evaluate (best threshold + calibration)
    y_prob = model.predict(X_val_list, batch_size=256).ravel()
    best_t, best_f1 = best_threshold(y_val, y_prob)
    y_pred = (y_prob >= best_t).astype(int)

    T = temperature_scale(y_prob, y_val)
    logit = np.log(np.clip(y_prob, 1e-6, 1-1e-6) / np.clip(1 - y_prob, 1e-6, 1.0))
    y_prob_cal = 1.0 / (1.0 + np.exp(-logit / T))
    y_pred_cal = (y_prob_cal >= best_t).astype(int)

    metrics = {
        "val_acc@0.50": float(accuracy_score(y_val, (y_prob >= 0.5).astype(int))),
        "val_f1@0.50": float(f1_score(y_val, (y_prob >= 0.5).astype(int))),
        "val_roc_auc": float(roc_auc_score(y_val, y_prob)),
        "val_pr_auc":  float(average_precision_score(y_val, y_prob)),
        "best_threshold": best_t,
        "val_acc@best_t": float(accuracy_score(y_val, y_pred)),
        "val_f1@best_t":  float(best_f1),
        "calibration_temperature": float(T),
        "val_roc_auc_cal": float(roc_auc_score(y_val, y_prob_cal)),
        "val_pr_auc_cal":  float(average_precision_score(y_val, y_prob_cal)),
        "val_acc@best_t_cal": float(accuracy_score(y_val, y_pred_cal)),
        "val_f1@best_t_cal":  float(f1_score(y_val, y_pred_cal)),
    }
    print("\n📊 Metrics:", json.dumps(metrics, indent=2))
    print("\n📊 Classification Report (calibrated @ best_t):\n",
          classification_report(y_val, y_pred_cal, digits=3))

    # ---- Save encoders, meta, scaler, metrics, temperature
    with open(OUT_DIR / "cat_maps.json", "w") as f:
        json.dump({k: v for k, v in cat_maps.items()}, f, indent=2)

    meta = {
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "cat_info": [{"name": n, "n_tokens": t, "emb_dim": d} for (n, t, d) in cat_info],
        "loss": ("focal" if args.focal else "bce"),
        "label_smoothing": args.label_smoothing,
        "used_cosine": args.cosine,
        "class_weights": bool(class_weights),
        "tf_version": tf.__version__,
    }
    with open(OUT_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(OUT_DIR / "temperature.json", "w") as f:
        json.dump({"temperature": float(T)}, f, indent=2)

    import joblib, matplotlib.pyplot as plt
    joblib.dump(scaler, OUT_DIR / "num_scaler.joblib")

    # Plots
    plt.figure(figsize=(8,4))
    plt.plot(hist.history.get("auc_pr", []), label="train PR-AUC")
    plt.plot(hist.history.get("val_auc_pr", []), label="val PR-AUC")
    plt.xlabel("Epoch"); plt.ylabel("PR-AUC"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG_DIR / "dl_pr_auc.png", dpi=150)

    plt.figure(figsize=(8,4))
    plt.plot(hist.history.get("loss", []), label="train loss")
    plt.plot(hist.history.get("val_loss", []), label="val loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG_DIR / "dl_loss.png", dpi=150)

    print("\n📁 Saved:")
    print(f"  - Best model: {OUT_DIR/'best_model.h5'}")
    print(f"  - Final model: {OUT_DIR/'final_model.h5'}")
    print(f"  - Label maps: {OUT_DIR/'cat_maps.json'}")
    print(f"  - Numeric scaler: {OUT_DIR/'num_scaler.joblib'}")
    print(f"  - Metrics: {OUT_DIR/'metrics.json'}")
    print(f"  - Temperature: {OUT_DIR/'temperature.json'}")
    print(f"  - Plots: {FIG_DIR/'dl_pr_auc.png'}, {FIG_DIR/'dl_loss.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=3)
    parser.add_argument("--units", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--emb_dropout", type=float, default=0.05)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--focal", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--class_weights", action="store_true")
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", action="store_true")
    args = parser.parse_args()
    main(args)
