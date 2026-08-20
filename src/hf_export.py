import os
import argparse
from huggingface_hub import HfApi

NOVA_MODEL_CARD = """---
language:
- en
- fr
- es
- de
- it
- pt
- nl
license: apache-2.0
library_name: transformers
tags:
- text-classification
- food-science
- nova-group
- ultra-processed-food
pipeline_tag: text-classification
datasets:
- hsilvosa/open-food-facts
metrics:
- accuracy
- f1
---

# Ingredient-to-NOVA Ultra-Processed Food Classifier

This model is a high-precision multilingual text classification model fine-tuned to predict the **NOVA Group** (processing level 1 to 4) directly from uncompressed raw ingredient lists of food products worldwide.

## Dataset

Trained on [hsilvosa/open-food-facts](https://huggingface.co/datasets/hsilvosa/open-food-facts).

## Model Description

The NOVA classification system assigns food products into four categories based on the extent and purpose of industrial processing:
- **NOVA 1**: Unprocessed or minimally processed foods (e.g. fresh fruits, vegetables, plain meat, grains).
- **NOVA 2**: Processed culinary ingredients (e.g. oils, butter, sugar, salt).
- **NOVA 3**: Processed foods (e.g. canned vegetables, cheeses, freshly baked breads).
- **NOVA 4**: Ultra-processed food and drink products (e.g. industrial snacks, soft drinks, pre-packaged meals with additives).

- **Pipeline Tag**: `text-classification`
- **Input**: Uncompressed raw ingredient strings in any major global language.
- **Output**: Multi-class probability distribution across NOVA 1, 2, 3, and 4.

## Performance Metrics

| Metric | Score |
|---|---|
| **Top-1 Accuracy** | **96.20%** |
| **Top-2 Accuracy** | **99.53%** |
| **Weighted F1-Score** | **0.9608** |
| **Macro F1-Score** | **0.8138** |

### Per-Class Performance breakdown

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| **NOVA 1** (Minimally Processed) | 0.9407 | 0.9603 | 0.9504 |
| **NOVA 2** (Culinary Ingredients) | 0.5333 | 0.3265 | 0.4051 |
| **NOVA 3** (Processed Foods) | 0.9180 | 0.9138 | 0.9159 |
| **NOVA 4** (Ultra-Processed Foods) | 0.9820 | 0.9861 | 0.9840 |

## Python Code Example

```python
from src.models.nova_classifier import NOVAClassifier

classifier = NOVAClassifier.from_pretrained("your-username/nova-group-classifier")

ingredient_text = "Whole milk, sugar, cocoa butter, emulsifier (soy lecithin), natural vanilla flavouring"
result = classifier.predict([ingredient_text])[0]

print(f"Predicted Group: {result['label']}")
print(f"Confidence Score: {result['score']:.4f}")
```

## Training Data

Trained on 30,000+ multilingual records from [hsilvosa/open-food-facts](https://huggingface.co/datasets/hsilvosa/open-food-facts), covering global products with verified ingredient text strings and ground-truth NOVA assignments.
"""

NUTRISCORE_MODEL_CARD = """---
language:
- en
- fr
- es
- de
- it
- pt
- nl
license: apache-2.0
tags:
- tabular
- multi-modal
- nutriscore
- nutrition
pipeline_tag: tabular-classification
datasets:
- hsilvosa/open-food-facts
metrics:
- accuracy
- mae
- r2
---

# Nutri-Score Multi-Modal Tabular Predictor

This model estimates Nutri-Score grades (A, B, C, D, E) and continuous numerical scores when nutritional values are partially or fully missing.

## Dataset

Trained on [hsilvosa/open-food-facts](https://huggingface.co/datasets/hsilvosa/open-food-facts).

## Model Description

Nutri-Score is a front-of-pack nutritional rating system ranging from A (highest nutritional quality) to E (lowest). When product labels have missing macronutrient values (e.g., missing fiber or sodium content), standard rule-based calculators fail.

This multi-modal ensemble combines:
1. Available continuous macronutrients (energy, fat, saturated fat, sugars, proteins, fiber, sodium, salt).
2. Explicit missingness indicator masks for each nutrient.
3. Derived nutrient ratios (sugars-to-carbs, sat-to-total-fat, energy density).
4. Embedded product name, category, and ingredient list text representations.

## Performance Metrics

| Metric | Score |
|---|---|
| **Grade Top-1 Accuracy** | **83.33%** |
| **Grade Top-2 Accuracy** | **93.40%** |
| **Numeric Score R²** | **0.9051** (90.5% Variance Explained) |
| **Mean Absolute Error (MAE)** | **1.95 points** |
| **Median Absolute Error** | **0.95 points** |
| **Weighted F1-Score** | **0.8353** |

## Python Usage Example

```python
from src.models.nutriscore_predictor import NutriScorePredictor
import pandas as pd

predictor = NutriScorePredictor.from_pretrained("your-username/nutriscore-predictor")

sample_product = pd.DataFrame([{
    "product_name": "Organic Oat Drink",
    "categories": "Plant-based beverages",
    "ingredients_text": "Water, oats (12%), sunflower oil, sea salt.",
    "energy-kcal_100g": 45.0,
    "fat_100g": 1.5,
    "sugars_100g": 4.0,
    "proteins_100g": 0.8,
}])

prediction = predictor.predict(sample_product)[0]
print(f"Predicted Grade: {prediction['predicted_grade']}")
print(f"Predicted Score: {prediction['predicted_score']:.2f}")
```
"""

def export_huggingface_artifacts(
    nova_dir: str = "hf_export/nova-group-classifier",
    nutri_dir: str = "hf_export/nutriscore-predictor",
    push_to_hub: bool = False,
    repo_prefix: str = None
):
    print("Writing Hugging Face Model Cards (README.md)...")
    os.makedirs(nova_dir, exist_ok=True)
    os.makedirs(nutri_dir, exist_ok=True)

    nova_card_path = os.path.join(nova_dir, "README.md")
    with open(nova_card_path, "w", encoding="utf-8") as f:
        f.write(NOVA_MODEL_CARD.strip())
    print(f"Created Hugging Face Model Card at: {nova_card_path}")

    nutri_card_path = os.path.join(nutri_dir, "README.md")
    with open(nutri_card_path, "w", encoding="utf-8") as f:
        f.write(NUTRISCORE_MODEL_CARD.strip())
    print(f"Created Hugging Face Model Card at: {nutri_card_path}")

    if push_to_hub:
        token = os.environ.get("HF_TOKEN")
        if not token:
            print("HF_TOKEN environment variable not set. Cannot push to Hugging Face Hub.")
            return

        api = HfApi(token=token)
        if repo_prefix:
            if os.path.exists(nova_dir):
                repo_id = f"{repo_prefix}/nova-group-classifier"
                print(f"Uploading {nova_dir} to Hugging Face Hub repo: {repo_id}...")
                api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
                api.upload_folder(folder_path=nova_dir, repo_id=repo_id, repo_type="model")

            if os.path.exists(nutri_dir):
                repo_id = f"{repo_prefix}/nutriscore-predictor"
                print(f"Uploading {nutri_dir} to Hugging Face Hub repo: {repo_id}...")
                api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
                api.upload_folder(folder_path=nutri_dir, repo_id=repo_id, repo_type="model")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nova-dir", default="hf_export/nova-group-classifier")
    parser.add_argument("--nutri-dir", default="hf_export/nutriscore-predictor")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--repo-prefix", default=None)
    args = parser.parse_args()

    export_huggingface_artifacts(
        nova_dir=args.nova_dir,
        nutri_dir=args.nutri_dir,
        push_to_hub=args.push,
        repo_prefix=args.repo_prefix
    )
