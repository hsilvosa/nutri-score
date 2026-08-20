import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, classification_report

from src.dataset import save_dataset_splits
from src.models.nutriscore_predictor import NutriScorePredictor, GRADE_ID2LABEL, GRADE_LABEL2ID

def train_nutriscore_model(
    data_dir: str = "data/processed",
    output_dir: str = "hf_export/nutriscore-predictor",
    sample_limit: int = None
):
    train_path = os.path.join(data_dir, "nutri_train.parquet")
    val_path = os.path.join(data_dir, "nutri_val.parquet")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        print("Dataset parquet splits not found. Creating splits...")
        save_dataset_splits(output_dir=data_dir, sample_size=30000)

    df_train = pd.read_parquet(train_path)
    df_val = pd.read_parquet(val_path)

    if sample_limit:
        df_train = df_train.head(sample_limit)
        df_val = df_val.head(sample_limit // 2)

    print(f"Loaded Nutri-Score train set: {len(df_train)} samples, val set: {len(df_val)} samples.")

    predictor = NutriScorePredictor(text_features=64)
    predictor.fit(df_train=df_train, df_val=df_val)

    print("\nEvaluating NutriScorePredictor on validation set...")
    preds = predictor.predict(df_val)
    
    val_pred_grades = [GRADE_LABEL2ID[p["predicted_grade"]] for p in preds]
    val_true_grades = df_val["grade_label"].values

    acc = accuracy_score(val_true_grades, val_pred_grades)
    f1 = f1_score(val_true_grades, val_pred_grades, average="macro")

    # Score MAE (for rows where ground truth nutriscore_score is available)
    valid_score_mask = ~df_val["nutriscore_score"].isna()
    if valid_score_mask.sum() > 0:
        true_scores = df_val.loc[valid_score_mask, "nutriscore_score"].values
        pred_scores = np.array([p["predicted_score"] for i, p in enumerate(preds) if valid_score_mask.iloc[i]])
        mae = mean_absolute_error(true_scores, pred_scores)
        print(f"Val Nutri-Score Numeric MAE: {mae:.4f}")

    print(f"Val Grade Accuracy: {acc:.4f} | Val Grade Macro F1: {f1:.4f}")
    print("\nClassification Report (Nutri-Score Grade Validation):")
    print(classification_report(val_true_grades, val_pred_grades, target_names=[GRADE_ID2LABEL[i] for i in range(5)]))

    predictor.save_pretrained(output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default="hf_export/nutriscore-predictor")
    args = parser.parse_args()

    train_nutriscore_model(
        sample_limit=args.limit,
        output_dir=args.output_dir
    )
