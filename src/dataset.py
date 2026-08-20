import argparse
import gzip
import json
import os
import re
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

DEFAULT_RAW_PATH = r"D:\datasets\open-food-facts\data\raw\2026-08-16\openfoodfacts-products.jsonl.gz"

NUTRIENT_FIELDS = [
    "energy-kcal_100g",
    "fat_100g",
    "saturated-fat_100g",
    "sugars_100g",
    "carbohydrates_100g",
    "proteins_100g",
    "fiber_100g",
    "salt_100g",
    "sodium_100g",
]

GRADE_MAP = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
GRADE_REV_MAP = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}

ULTRA_PROCESSED_KEYWORDS = [
    "e1", "e2", "e3", "e4", "e5", "e6", "e9",
    "emulsifier", "flavor", "flavour", "aroma", "arome", "color", "colour", "preservative",
    "sweetener", "edulcorant", "thickener", "stabilizer", "stabilisant", "gelling", "dextrose",
    "maltodextrin", "glucose-fructose", "corn syrup", "hydrogenated", "hydrogénée", "palm oil",
    "modified starch", "amidon modifi", "soy lecithin", "lécithine de soja", "xanthan",
    "carrageenan", "carraghénane", "monosodium glutamate", "glutamate", "sucralose", "aspartame"
]

def parse_float(val):
    if val is None:
        return np.nan
    try:
        f = float(val)
        return f if np.isfinite(f) and f >= 0 else np.nan
    except (ValueError, TypeError):
        return np.nan

def clean_text(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    text = re.sub(r"^[a-z]{2}:", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def count_additives(text: str) -> int:
    text_lower = text.lower()
    return sum(1 for kw in ULTRA_PROCESSED_KEYWORDS if kw in text_lower)

def process_product_record(raw_obj: dict) -> dict | None:
    code = raw_obj.get("code")
    raw_ing = raw_obj.get("ingredients_text")
    if not raw_ing or not isinstance(raw_ing, str) or len(raw_ing.strip()) < 5:
        return None

    cleaned_ingredients = clean_text(raw_ing)
    if len(cleaned_ingredients) < 5:
        return None

    # Parse NOVA group (1 to 4)
    nova_val = raw_obj.get("nova_group") or raw_obj.get("nova_groups")
    try:
        nova_val = int(nova_val) if nova_val is not None else None
    except (ValueError, TypeError):
        nova_val = None

    nova_group = nova_val if (nova_val in [1, 2, 3, 4]) else None

    # Parse Nutri-Score grade
    grade_str = raw_obj.get("nutriscore_grade") or raw_obj.get("nutrition_grades")
    if grade_str and isinstance(grade_str, str):
        grade_str = grade_str.lower().strip()
    nutriscore_grade = GRADE_MAP.get(grade_str) if grade_str in GRADE_MAP else None

    # Parse Nutri-Score score
    score_val = raw_obj.get("nutriscore_score")
    try:
        nutriscore_score = float(score_val) if score_val is not None else np.nan
    except (ValueError, TypeError):
        nutriscore_score = np.nan

    # Parse nutriments
    nutriments = raw_obj.get("nutriments") or {}
    nutr_data = {}
    for n_field in NUTRIENT_FIELDS:
        nutr_data[n_field] = parse_float(nutriments.get(n_field))

    # Calculate sodium if missing but salt present
    if np.isnan(nutr_data["sodium_100g"]) and not np.isnan(nutr_data["salt_100g"]):
        nutr_data["sodium_100g"] = nutr_data["salt_100g"] / 2.5
    elif np.isnan(nutr_data["salt_100g"]) and not np.isnan(nutr_data["sodium_100g"]):
        nutr_data["salt_100g"] = nutr_data["sodium_100g"] * 2.5

    # Compute derived nutrient ratios
    sugars = nutr_data["sugars_100g"]
    carbs = nutr_data["carbohydrates_100g"]
    sat_fat = nutr_data["saturated-fat_100g"]
    fat = nutr_data["fat_100g"]

    nutr_data["sugars_carbs_ratio"] = (sugars / carbs) if (not np.isnan(sugars) and not np.isnan(carbs) and carbs > 0) else np.nan
    nutr_data["sat_total_fat_ratio"] = (sat_fat / fat) if (not np.isnan(sat_fat) and not np.isnan(fat) and fat > 0) else np.nan
    nutr_data["additive_count"] = count_additives(cleaned_ingredients)

    # General metadata
    product_name = clean_text(raw_obj.get("product_name") or "")
    categories = clean_text(raw_obj.get("categories") or "")
    brands = clean_text(raw_obj.get("brands") or "")

    return {
        "code": code,
        "product_name": product_name,
        "brands": brands,
        "categories": categories,
        "ingredients_text": cleaned_ingredients,
        "nova_group": nova_group,  # 1, 2, 3, 4
        "nutriscore_grade": nutriscore_grade,  # 0, 1, 2, 3, 4
        "nutriscore_score": nutriscore_score,
        **nutr_data,
    }

def load_processed_dataset(
    gz_path: str = DEFAULT_RAW_PATH,
    sample_size: int = 50000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    print(f"Reading dataset from {gz_path} (target: {sample_size} records per task)...")

    if not os.path.exists(gz_path):
        raise FileNotFoundError(f"Dataset path not found: {gz_path}")

    with gzip.open(gz_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            try:
                raw_obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec = process_product_record(raw_obj)
            if rec is not None and (rec["nova_group"] is not None or rec["nutriscore_grade"] is not None):
                records.append(rec)
                if len(records) >= sample_size * 2.5:
                    break

    df_all = pd.DataFrame(records)
    print(f"Extracted {len(df_all)} total raw valid products.")

    # Filter NOVA dataset
    df_nova = df_all.dropna(subset=["nova_group"]).copy()
    df_nova["nova_label"] = df_nova["nova_group"].astype(int) - 1  # 0, 1, 2, 3

    if len(df_nova) > sample_size:
        df_nova = df_nova.sample(n=sample_size, random_state=seed)

    # Filter Nutri-Score dataset
    df_nutri = df_all.dropna(subset=["nutriscore_grade"]).copy()
    df_nutri["grade_label"] = df_nutri["nutriscore_grade"].astype(int)

    if len(df_nutri) > sample_size:
        df_nutri = df_nutri.sample(n=sample_size, random_state=seed)

    print(f"NOVA dataset size: {len(df_nova)} samples.")
    print(f"Nutri-Score dataset size: {len(df_nutri)} samples.")

    return df_nova, df_nutri

def save_dataset_splits(output_dir: str = "data/processed", sample_size: int = 30000):
    os.makedirs(output_dir, exist_ok=True)
    df_nova, df_nutri = load_processed_dataset(sample_size=sample_size)

    # Split NOVA dataset
    nova_train, nova_temp = train_test_split(df_nova, test_size=0.3, random_state=42, stratify=df_nova["nova_label"])
    nova_val, nova_test = train_test_split(nova_temp, test_size=0.5, random_state=42, stratify=nova_temp["nova_label"])

    nova_train.to_parquet(os.path.join(output_dir, "nova_train.parquet"))
    nova_val.to_parquet(os.path.join(output_dir, "nova_val.parquet"))
    nova_test.to_parquet(os.path.join(output_dir, "nova_test.parquet"))

    # Split Nutri-Score dataset
    nutri_train, nutri_temp = train_test_split(df_nutri, test_size=0.3, random_state=42, stratify=df_nutri["grade_label"])
    nutri_val, nutri_test = train_test_split(nutri_temp, test_size=0.5, random_state=42, stratify=nutri_temp["grade_label"])

    nutri_train.to_parquet(os.path.join(output_dir, "nutri_train.parquet"))
    nutri_val.to_parquet(os.path.join(output_dir, "nutri_val.parquet"))
    nutri_test.to_parquet(os.path.join(output_dir, "nutri_test.parquet"))

    print(f"Successfully saved parquet splits to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-path", default=DEFAULT_RAW_PATH)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--sample-size", type=int, default=30000)
    args = parser.parse_args()

    save_dataset_splits(output_dir=args.output_dir, sample_size=args.sample_size)
