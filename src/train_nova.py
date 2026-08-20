import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.dataset import save_dataset_splits
from src.models.nova_classifier import NOVAClassifier, DEFAULT_MODEL_NAME, ID2LABEL

def train_nova_model(
    model_name: str = DEFAULT_MODEL_NAME,
    data_dir: str = "data/processed",
    output_dir: str = "hf_export/nova-group-classifier",
    epochs: int = 1,
    sample_limit: int = None
):
    train_path = os.path.join(data_dir, "nova_train.parquet")
    val_path = os.path.join(data_dir, "nova_val.parquet")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        print("Dataset parquet splits not found. Creating splits...")
        save_dataset_splits(output_dir=data_dir, sample_size=30000)

    df_train = pd.read_parquet(train_path)
    df_val = pd.read_parquet(val_path)

    if sample_limit:
        df_train = df_train.head(sample_limit)
        df_val = df_val.head(sample_limit // 2)

    print(f"Loaded NOVA train set: {len(df_train)} samples, val set: {len(df_val)} samples.")

    nova_clf = NOVAClassifier(model_name_or_path=model_name)
    nova_clf.fit(texts=df_train["ingredients_text"].values, labels=df_train["nova_label"].values)

    # Validation Evaluation
    print("\nEvaluating NOVAClassifier on validation set...")
    val_preds_dict = nova_clf.predict(df_val["ingredients_text"].tolist())
    val_preds = [list(ID2LABEL.values()).index(p["label"]) for p in val_preds_dict]
    val_labels = df_val["nova_label"].values

    acc = accuracy_score(val_labels, val_preds)
    f1 = f1_score(val_labels, val_preds, average="macro")
    print(f"NOVA Validation Accuracy: {acc:.4f} | Validation Macro F1: {f1:.4f}")

    print("\nClassification Report (NOVA Validation):")
    print(classification_report(val_labels, val_preds, target_names=[ID2LABEL[i] for i in range(4)]))

    # Save HuggingFace Staging Directory
    nova_clf.save_pretrained(output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default="hf_export/nova-group-classifier")
    args = parser.parse_args()

    train_nova_model(
        model_name=args.model_name,
        sample_limit=args.limit,
        output_dir=args.output_dir
    )
