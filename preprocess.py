# preprocess_nlp.py
import pandas as pd
import spacy
import sys

def preprocess_nlp(csv_path, text_columns=None):
    # Load spaCy model
    print("🔄 Loading spaCy model (en_core_web_sm)...")
    nlp = spacy.load("en_core_web_sm")

    # Load dataset
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ Error reading CSV file: {e}")
        sys.exit(1)

    print("="*50)
    print(f"📂 Dataset loaded: {csv_path}")
    print(f"🔹 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print("="*50)

    # Info about dataset
    print("\n[INFO]")
    print(df.info())

    # Summary statistics
    print("\n[SUMMARY STATISTICS]")
    print(df.describe(include='all').transpose())



    print("\n[MISSING VALUES PER COLUMN]")
    print(df.isnull().sum())

    if not text_columns:
        text_columns = df.select_dtypes(include=['object']).columns.tolist()

    print(f"\n📝 Text columns detected for NLP preprocessing: {text_columns}")

    for col in text_columns:
        print(f"\n🔍 Processing text column: {col}")
        token_counts = []
        lemmas = []
        entities = []

        for text in df[col].astype(str):
            doc = nlp(text)
            token_counts.append(len(doc))
            lemmas.append(" ".join([token.lemma_ for token in doc if not token.is_punct]))
            entities.append(", ".join([ent.text for ent in doc.ents]))

        df[f"{col}_token_count"] = token_counts
        df[f"{col}_lemmas"] = lemmas
        df[f"{col}_entities"] = entities


    output_path = "processed_nlp_dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"\n✅ Preprocessed dataset saved as: {output_path}")

    return df

