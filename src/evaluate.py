import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    top_k_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    mean_absolute_error,
    root_mean_squared_error,
    median_absolute_error,
    r2_score,
    confusion_matrix,
    classification_report,
)

from src.models.nova_classifier import NOVAClassifier, ID2LABEL as NOVA_ID2LABEL
from src.models.nutriscore_predictor import NutriScorePredictor, GRADE_ID2LABEL, GRADE_LABEL2ID

def print_ascii_confusion_matrix(cm: np.ndarray, labels: list[str]):
    print("\nConfusion Matrix:")
    title = "True \\ Pred"
    header = f"{title:<25} | " + " | ".join([f"{lbl[:8]:>8}" for lbl in labels])
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for i, row_lbl in enumerate(labels):
        row_str = f"{row_lbl[:25]:<25} | " + " | ".join([f"{val:8d}" for val in cm[i]])
        print(row_str)
    print("-" * len(header))

def evaluate_models(
    data_dir: str = "data/processed",
    nova_dir: str = "hf_export/nova-group-classifier",
    nutri_dir: str = "hf_export/nutriscore-predictor"
):
    nova_test_path = os.path.join(data_dir, "nova_test.parquet")
    nutri_test_path = os.path.join(data_dir, "nutri_test.parquet")

    print("=" * 75)
    print("COMPREHENSIVE EVALUATION SUITE: Nutri-Score & Ultra-Processed Food Classifier")
    print("=" * 75)

    # 1. Evaluate NOVA Classifier
    if os.path.exists(nova_dir) and os.path.exists(nova_test_path):
        print(f"\n1. EVALUATING NOVA GROUP CLASSIFIER ({nova_dir})...")
        df_nova_test = pd.read_parquet(nova_test_path)
        nova_clf = NOVAClassifier.from_pretrained(nova_dir)

        preds = nova_clf.predict(df_nova_test["ingredients_text"].tolist())
        pred_labels = [list(NOVA_ID2LABEL.values()).index(p["label"]) for p in preds]
        probs_matrix = np.array([[p["probabilities"][NOVA_ID2LABEL[j]] for j in range(4)] for p in preds])
        true_labels = df_nova_test["nova_label"].values

        acc = accuracy_score(true_labels, pred_labels)
        top2_acc = top_k_accuracy_score(true_labels, probs_matrix, k=2, labels=list(range(4)))
        macro_f1 = f1_score(true_labels, pred_labels, average="macro")
        weighted_f1 = f1_score(true_labels, pred_labels, average="weighted")
        cm = confusion_matrix(true_labels, pred_labels, labels=list(range(4)))

        print("\n--- Summary Performance Metrics ---")
        print(f"Top-1 Accuracy     : {acc * 100:.2f}%")
        print(f"Top-2 Accuracy     : {top2_acc * 100:.2f}%")
        print(f"Macro F1-Score     : {macro_f1:.4f}")
        print(f"Weighted F1-Score  : {weighted_f1:.4f}")

        print("\n--- Detailed Classification Report ---")
        print(classification_report(true_labels, pred_labels, target_names=[NOVA_ID2LABEL[i] for i in range(4)], digits=4))
        
        print_ascii_confusion_matrix(cm, [f"NOVA {i+1}" for i in range(4)])
    else:
        print(f"Skipping NOVA evaluation: Path '{nova_dir}' or test data '{nova_test_path}' missing.")

    # 2. Evaluate Nutri-Score Predictor
    if os.path.exists(nutri_dir) and os.path.exists(nutri_test_path):
        print(f"\n2. EVALUATING NUTRI-SCORE PREDICTOR ({nutri_dir})...")
        df_nutri_test = pd.read_parquet(nutri_test_path)
        
        predictor = NutriScorePredictor.from_pretrained(nutri_dir)
        preds = predictor.predict(df_nutri_test)
        
        pred_grades = [GRADE_LABEL2ID[p["predicted_grade"]] for p in preds]
        probs_matrix = np.array([[p["grade_probabilities"][GRADE_ID2LABEL[j]] for j in range(5)] for p in preds])
        true_grades = df_nutri_test["grade_label"].values

        acc = accuracy_score(true_grades, pred_grades)
        top2_acc = top_k_accuracy_score(true_grades, probs_matrix, k=2, labels=list(range(5)))
        macro_f1 = f1_score(true_grades, pred_grades, average="macro")
        weighted_f1 = f1_score(true_grades, pred_grades, average="weighted")
        cm = confusion_matrix(true_grades, pred_grades, labels=list(range(5)))

        print("\n--- Grade Classification Performance Metrics ---")
        print(f"Grade Accuracy (Top-1): {acc * 100:.2f}%")
        print(f"Grade Accuracy (Top-2): {top2_acc * 100:.2f}%")
        print(f"Macro F1-Score        : {macro_f1:.4f}")
        print(f"Weighted F1-Score     : {weighted_f1:.4f}")

        # Continuous score evaluation
        valid_score_mask = ~df_nutri_test["nutriscore_score"].isna()
        if valid_score_mask.sum() > 0:
            true_scores = df_nutri_test.loc[valid_score_mask, "nutriscore_score"].values
            pred_scores = np.array([p["predicted_score"] for i, p in enumerate(preds) if valid_score_mask.iloc[i]])
            
            mae = mean_absolute_error(true_scores, pred_scores)
            rmse = root_mean_squared_error(true_scores, pred_scores)
            med_ae = median_absolute_error(true_scores, pred_scores)
            r2 = r2_score(true_scores, pred_scores)

            print("\n--- Numeric Score Regression Performance Metrics ---")
            print(f"Mean Absolute Error (MAE)   : {mae:.4f}")
            print(f"Root Mean Squared Error     : {rmse:.4f}")
            print(f"Median Absolute Error       : {med_ae:.4f}")
            print(f"R^2 Score                   : {r2:.4f}")

        print("\n--- Detailed Classification Report ---")
        print(classification_report(true_grades, pred_grades, target_names=[GRADE_ID2LABEL[i] for i in range(5)], digits=4))

        print_ascii_confusion_matrix(cm, [f"Grade {GRADE_ID2LABEL[i]}" for i in range(5)])
    else:
        print(f"Skipping Nutri-Score evaluation: Path '{nutri_dir}' or test data '{nutri_test_path}' missing.")

    print("\nEvaluation suite execution complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--nova-dir", default="hf_export/nova-group-classifier")
    parser.add_argument("--nutri-dir", default="hf_export/nutriscore-predictor")
    args = parser.parse_args()

    evaluate_models(data_dir=args.data_dir, nova_dir=args.nova_dir, nutri_dir=args.nutri_dir)
