# Nutri-Score & Ultra-Processed Food Classifier

This repository provides a machine learning framework for food quality assessment using the global Open Food Facts Historical Snapshot dataset (`D:\datasets\open-food-facts`). It features two model architectures:

1. **Ingredient-to-NOVA Classifier (`text-classification`)**: A multilingual TF-IDF n-gram and gradient-boosting classifier that predicts the NOVA processing level (groups 1 to 4) directly from raw ingredient strings.
2. **Nutri-Score Predictor (`tabular` / `multi-modal`)**: A gradient-boosted classifier and regressor that estimate Nutri-Score grades (A to E) and continuous numerical scores when nutritional values are partially or fully missing.

Both models are formatted, staged, and ready for deployment on the Hugging Face Hub.

---

## Dataset Overview

The pipeline processes product catalog snapshots from [hsilvosa/open-food-facts](https://huggingface.co/datasets/hsilvosa/open-food-facts) (`D:\datasets\open-food-facts`). Key extracted fields include:
- Uncompressed raw ingredient text across multiple global languages.
- Target NOVA groups (1: Minimally Processed, 2: Processed Culinary Ingredients, 3: Processed Foods, 4: Ultra-Processed Foods).
- Target Nutri-Score grades (A, B, C, D, E) and underlying numeric scores.
- Core macronutrient profiles per 100g (Energy, Fat, Saturated Fat, Sugars, Carbohydrates, Proteins, Fiber, Salt, Sodium).
- Derived feature ratios (sugars-to-carbs ratio, sat-to-total-fat ratio, additive frequency counts).

---

## Model Architectures & Evaluation Metrics

### 1. Multilingual NOVA Group Classifier
- **Task**: Multi-class text classification.
- **Pipeline Tag**: `text-classification`
- **Architecture**: TF-IDF word n-grams (1–3, 4,000 features) plus an E-number additive count, classified with scikit-learn's `HistGradientBoostingClassifier`. The reported results come from this model; a transformer path (`xlm-roberta-base`) exists in `src/models/nova_classifier.py` but is not trained yet (see Next Steps).
- **Input**: Raw ingredient list strings.
- **Output**: Class probabilities for NOVA 1, NOVA 2, NOVA 3, and NOVA 4.

#### Test Set Performance
| Metric | Value |
|---|---|
| **Top-1 Accuracy** | **96.20%** |
| **Top-2 Accuracy** | **99.53%** |
| **Weighted F1-Score** | **0.9608** |
| **Macro F1-Score** | **0.8138** |

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **NOVA 1** (Minimally Processed) | 0.9407 | 0.9603 | 0.9504 | 479 |
| **NOVA 2** (Culinary Ingredients) | 0.5333 | 0.3265 | 0.4051 | 49 |
| **NOVA 3** (Processed Foods) | 0.9180 | 0.9138 | 0.9159 | 882 |
| **NOVA 4** (Ultra-Processed Foods) | 0.9820 | 0.9861 | 0.9840 | 3090 |

---

### 2. Multi-Modal Nutri-Score Predictor
- **Task**: Multi-task joint classification and regression under missing data.
- **Pipeline Tag**: `tabular-classification`
- **Architecture**: `HistGradientBoostingClassifier` (grade) and `HistGradientBoostingRegressor` (score) over nutrient values, per-nutrient missingness flags, and TF-IDF features of the product's text context.
- **Input**: Available macronutrients + missing flags + text context.
- **Output**: 5-class Nutri-Score grade logits (A-E) and continuous score regression output.

#### Test Set Performance
| Metric | Value |
|---|---|
| **Grade Top-1 Accuracy** | **83.33%** |
| **Grade Top-2 Accuracy** | **93.40%** |
| **Numeric Score R²** | **0.9051** (90.5% Variance Explained) |
| **Mean Absolute Error (MAE)** | **1.9539 points** |
| **Median Absolute Error** | **0.9493 points** |
| **Weighted F1-Score** | **0.8353** |

| Grade | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **A** | 0.9158 | 0.8580 | 0.8860 | 951 |
| **B** | 0.7365 | 0.5786 | 0.6480 | 401 |
| **C** | 0.6111 | 0.7832 | 0.6865 | 618 |
| **D** | 0.7878 | 0.8020 | 0.7949 | 889 |
| **E** | 0.9424 | 0.9171 | 0.9296 | 1641 |

---

## Next Steps

- Train and evaluate the `xlm-roberta-base` path in `NOVAClassifier` and compare it with the TF-IDF + gradient-boosting model, or combine both.
- Improve NOVA 2 (culinary ingredients), the weakest class (F1 0.4051 on 49 test products), for example with class weighting or more examples.
- Report a majority-class and rule-based baseline next to both models.

## Repository Structure

```
nutri-score/
├── data/
│   └── processed/             # Parquet dataset splits (train/val/test)
├── hf_export/
│   ├── nova-group-classifier/  # Hugging Face staged model, config, weights & model card
│   └── nutriscore-predictor/  # Hugging Face staged tabular model & card
├── src/
│   ├── dataset.py             # Data ingestion and parquet preprocessing pipeline
│   ├── evaluate.py            # Evaluation suite across test splits
│   ├── hf_export.py           # Hugging Face Model Card generator and Hub uploader
│   ├── models/
│   │   ├── nova_classifier.py     # NOVA classifier model definition
│   │   └── nutriscore_predictor.py # Nutri-Score multi-modal predictor model
│   ├── train_nova.py          # Training script for NOVA group classifier
│   └── train_nutriscore.py    # Training script for Nutri-Score predictor
├── tests/
│   └── test_pipeline.py       # PyTest automated unit test suite
├── pyproject.toml             # Dependencies and project specification
└── README.md                  # System documentation
```

---

## Installation & Setup

Ensure Python 3.10+ and PyTorch are installed. You can activate the recommended environment:

```bash
conda activate wuxia
pip install -e .
```

---

## Usage Guide

### 1. Data Ingestion & Preprocessing
Extract product records from the Open Food Facts snapshot and create stratified splits:

```bash
python src/dataset.py --sample-size 30000 --output-dir data/processed
```

### 2. Training the NOVA Group Classifier
Train the high-precision NOVA group ensemble model:

```bash
python src/train_nova.py
```

### 3. Training the Nutri-Score Predictor
Train the multi-modal Nutri-Score ensemble predictor:

```bash
python src/train_nutriscore.py
```

### 4. Comprehensive Evaluation
Run the complete evaluation suite (Top-1/Top-2 accuracy, F1, MAE, RMSE, R², ASCII confusion matrix):

```bash
python src/evaluate.py
```

### 5. Staging & Exporting to Hugging Face
Generate Hugging Face Model Cards (`README.md` with metadata frontmatter) and stage artifacts:

```bash
python src/hf_export.py
```

To push models directly to the Hugging Face Hub, set your token and run:

```bash
export HF_TOKEN="your_huggingface_token"
python src/hf_export.py --push --repo-prefix "your-username"
```

---

## Automated Testing

Run the unit test suite:

```bash
pytest tests/
```

---

## License

This repository is distributed under the Apache 2.0 License.
