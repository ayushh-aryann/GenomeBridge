import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("processed_with_divergence_augmented.csv")

print(f"Total records: {len(df)}")

# Features and target
X = df.drop(columns=["Pathogenic_Label"])
y = df["Pathogenic_Label"]

# Handle missing values: fill NaN with placeholder for categorical, median for numeric
for col in X.columns:
    if X[col].dtype == "object":  
        X[col] = X[col].fillna("Unknown")  # categorical → 'Unknown'
    else:
        X[col] = X[col].fillna(X[col].median())  # numeric → median

# Encode categorical columns
categorical_cols = X.select_dtypes(include=['object']).columns
encoder = LabelEncoder()
for col in categorical_cols:
    X[col] = encoder.fit_transform(X[col].astype(str))

# Scale numeric values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("✅ After SMOTE:", X_train_res.shape, y_train_res.shape)

# Train RandomForest
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42,
    class_weight="balanced"
)

rf.fit(X_train_res, y_train_res)

# Evaluate
y_pred = rf.predict(X_test)
print("\n🎯 Test Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
