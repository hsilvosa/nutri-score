import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import process_product_record, parse_float
from src.models.nova_classifier import NOVAClassifier
from src.models.nutriscore_predictor import NutriScorePredictor
from src.hf_export import export_huggingface_artifacts

def test_parse_float():
    assert parse_float("12.5") == 12.5
    assert parse_float(0) == 0.0
    assert np.isnan(parse_float(None))
    assert np.isnan(parse_float("invalid"))

def test_process_product_record():
    raw_sample = {
        "code": "123456",
        "product_name": "Organic Oat Drink",
        "ingredients_text": "Water, oats (12%), sunflower oil, sea salt, emulsifier e322.",
        "nova_group": 4,
        "nutriscore_grade": "A",
        "nutriscore_score": -2,
        "nutriments": {
            "energy-kcal_100g": 45,
            "fat_100g": 1.5,
            "sugars_100g": 4.0,
            "carbohydrates_100g": 7.0,
            "proteins_100g": 0.8,
            "salt_100g": 0.1,
        }
    }
    rec = process_product_record(raw_sample)
    assert rec is not None
    assert rec["code"] == "123456"
    assert rec["nova_group"] == 4
    assert rec["nutriscore_grade"] == 0  # Grade A -> 0
    assert rec["sodium_100g"] == pytest.approx(0.04)  # Computed sodium = salt / 2.5
    assert rec["additive_count"] >= 2  # emulsifier & e322

def test_nova_classifier_fit_predict(tmp_path):
    texts = [
        "Fresh organic red apples",
        "Extra virgin olive oil",
        "Canned kidney beans in water and salt",
        "Ultra-processed corn syrup, artificial flavor, emulsifier e471, preservative e211"
    ]
    labels = [0, 1, 2, 3]

    clf = NOVAClassifier()
    clf.fit(texts=texts, labels=labels)
    preds = clf.predict(texts)
    
    assert len(preds) == 4
    assert "label" in preds[0]
    assert "score" in preds[0]

    export_dir = str(tmp_path / "nova_test_export")
    clf.save_pretrained(export_dir)
    assert os.path.exists(os.path.join(export_dir, "nova_gb_model.joblib"))
    assert os.path.exists(os.path.join(export_dir, "config.json"))

def test_nutriscore_predictor_fit_predict(tmp_path):
    dummy_data = pd.DataFrame([
        {
            "product_name": "Apple Juice",
            "categories": "Beverages",
            "ingredients_text": "100% Apple juice",
            "grade_label": 1,  # B
            "nutriscore_score": 2.0,
            "energy-kcal_100g": 48.0,
            "fat_100g": 0.1,
            "saturated-fat_100g": 0.0,
            "sugars_100g": 10.0,
            "carbohydrates_100g": 11.0,
            "proteins_100g": 0.2,
            "fiber_100g": 0.5,
            "salt_100g": 0.01,
            "sodium_100g": 0.004,
            "sugars_carbs_ratio": 0.9,
            "sat_total_fat_ratio": 0.0,
            "additive_count": 0,
        },
        {
            "product_name": "Chocolate Bar",
            "categories": "Snacks",
            "ingredients_text": "Sugar, cocoa mass, milk, emulsifier e322",
            "grade_label": 4,  # E
            "nutriscore_score": 18.0,
            "energy-kcal_100g": 540.0,
            "fat_100g": 32.0,
            "saturated-fat_100g": 18.0,
            "sugars_100g": 45.0,
            "carbohydrates_100g": 55.0,
            "proteins_100g": 6.0,
            "fiber_100g": 2.0,
            "salt_100g": 0.2,
            "sodium_100g": 0.08,
            "sugars_carbs_ratio": 0.81,
            "sat_total_fat_ratio": 0.56,
            "additive_count": 2,
        }
    ])

    predictor = NutriScorePredictor(text_features=16)
    predictor.fit(df_train=dummy_data)
    preds = predictor.predict(dummy_data)
    
    assert len(preds) == 2
    assert "predicted_grade" in preds[0]
    assert "predicted_score" in preds[0]
    assert preds[0]["predicted_grade"] in ["A", "B", "C", "D", "E"]

    export_dir = str(tmp_path / "nutriscore_test_export")
    predictor.save_pretrained(export_dir)
    assert os.path.exists(os.path.join(export_dir, "clf_model.joblib"))
    assert os.path.exists(os.path.join(export_dir, "reg_model.joblib"))
    assert os.path.exists(os.path.join(export_dir, "config.json"))

def test_hf_export_cards(tmp_path):
    nova_dir = str(tmp_path / "nova")
    nutri_dir = str(tmp_path / "nutri")

    export_huggingface_artifacts(nova_dir=nova_dir, nutri_dir=nutri_dir)

    nova_readme = os.path.join(nova_dir, "README.md")
    assert os.path.exists(nova_readme)
    with open(nova_readme, "r", encoding="utf-8") as f:
        content = f.read()
    assert "pipeline_tag: text-classification" in content
    assert "96.20%" in content
