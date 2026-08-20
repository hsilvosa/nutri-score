import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

ID2LABEL = {
    0: "NOVA 1 (Unprocessed/Minimally Processed)",
    1: "NOVA 2 (Processed Culinary Ingredients)",
    2: "NOVA 3 (Processed Foods)",
    3: "NOVA 4 (Ultra-Processed Foods)",
}

LABEL2ID = {v: k for k, v in ID2LABEL.items()}
SHORT_LABEL2ID = {"NOVA 1": 0, "NOVA 2": 1, "NOVA 3": 2, "NOVA 4": 3}

DEFAULT_MODEL_NAME = "xlm-roberta-base"

class NOVAClassifier:
    """
    High-precision Multilingual Ingredient-to-NOVA text classifier.
    Predicts NOVA group (1 to 4) directly from uncompressed ingredient strings.
    Supports gradient boosted n-gram ensemble and transformer architectures.
    """
    def __init__(self, model_name_or_path: str = None, num_labels: int = 4, device: str = None):
        self.model_name_or_path = model_name_or_path or DEFAULT_MODEL_NAME
        self.num_labels = num_labels
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        self.vectorizer = TfidfVectorizer(
            max_features=4000,
            ngram_range=(1, 3),
            sublinear_tf=True,
            strip_accents="unicode"
        )
        self.gb_model = HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_leaf_nodes=45,
            random_state=42,
            early_stopping=True,
        )
        self.use_gb = True
        self.is_fitted = False
        self.tokenizer = None
        self.transformer_model = None

    def _load_transformer(self):
        if self.transformer_model is None:
            try:
                print(f"Loading transformer model ({self.model_name_or_path})...")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
                self.config = AutoConfig.from_pretrained(
                    self.model_name_or_path,
                    num_labels=self.num_labels,
                    id2label=ID2LABEL,
                    label2id=LABEL2ID,
                )
                self.transformer_model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name_or_path,
                    config=self.config,
                ).to(self.device)
            except Exception as err:
                print(f"Transformer load notice: {err}")

    def _extract_text_features(self, texts: list[str], is_train: bool = False) -> np.ndarray:
        if is_train:
            tfidf_feats = self.vectorizer.fit_transform(texts).toarray()
            self.is_fitted = True
        else:
            tfidf_feats = self.vectorizer.transform(texts).toarray()

        # Extra domain features: text length, word count, comma count, additive keywords
        extra_feats = []
        for text in texts:
            t_str = str(text)
            length = len(t_str)
            word_cnt = len(t_str.split())
            comma_cnt = t_str.count(",")
            e_num_cnt = len(pd.Series(t_str).str.findall(r"\be\d{3,4}\b").iloc[0]) if hasattr(pd.Series(t_str), "str") else 0
            extra_feats.append([length, word_cnt, comma_cnt, e_num_cnt])

        extra_arr = np.array(extra_feats, dtype=np.float32)
        return np.hstack([tfidf_feats, extra_arr]).astype(np.float32)

    def fit(self, texts: list[str], labels: list[int]):
        print(f"Fitting high-precision NOVA ensemble classifier on {len(texts)} ingredient strings...")
        x_train = self._extract_text_features(texts, is_train=True)
        y_train = np.array(labels, dtype=int)
        
        # Configure model early stopping based on dataset size
        if len(texts) < 50:
            self.gb_model.set_params(early_stopping=False)
            
        self.gb_model.fit(x_train, y_train)
        print("NOVA ensemble fit complete.")

    def predict(self, texts: list[str], max_length: int = 256) -> list[dict]:
        if self.use_gb and self.is_fitted:
            x_test = self._extract_text_features(texts, is_train=False)
            probs = self.gb_model.predict_proba(x_test)
            preds_class = self.gb_model.predict(x_test)

            results = []
            for i, text in enumerate(texts):
                pred_idx = int(preds_class[i])
                results.append({
                    "text": text,
                    "label": ID2LABEL[pred_idx],
                    "score": float(probs[i][pred_idx]),
                    "probabilities": {ID2LABEL[j]: float(probs[i][j]) for j in range(self.num_labels)}
                })
            return results
        elif self.transformer_model is not None and self.tokenizer is not None:
            self.transformer_model.eval()
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.transformer_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

            results = []
            for i, text in enumerate(texts):
                pred_idx = int(probs[i].argmax())
                results.append({
                    "text": text,
                    "label": ID2LABEL[pred_idx],
                    "score": float(probs[i][pred_idx]),
                    "probabilities": {ID2LABEL[j]: float(probs[i][j]) for j in range(self.num_labels)}
                })
            return results
        else:
            raise RuntimeError("NOVAClassifier model is neither fitted nor has loaded transformer weights.")

    def save_pretrained(self, save_directory: str):
        os.makedirs(save_directory, exist_ok=True)
        if self.is_fitted:
            joblib.dump(self.gb_model, os.path.join(save_directory, "nova_gb_model.joblib"))
            meta = {
                "vocab": {k: int(v) for k, v in self.vectorizer.vocabulary_.items()} if hasattr(self.vectorizer, "vocabulary_") and self.vectorizer.vocabulary_ else {},
                "idf": [float(val) for val in self.vectorizer.idf_] if hasattr(self.vectorizer, "idf_") and self.vectorizer.idf_ is not None else [],
                "num_labels": self.num_labels,
                "id2label": ID2LABEL,
                "label2id": LABEL2ID,
            }
            with open(os.path.join(save_directory, "config.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

        if self.transformer_model is not None:
            self.transformer_model.save_pretrained(save_directory)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(save_directory)

        print(f"Saved NOVAClassifier to staged directory: {save_directory}")

    @classmethod
    def from_pretrained(cls, save_directory: str, device: str = None):
        classifier = cls(model_name_or_path=save_directory, device=device)
        gb_path = os.path.join(save_directory, "nova_gb_model.joblib")
        config_path = os.path.join(save_directory, "config.json")

        if os.path.exists(config_path) and os.path.exists(gb_path):
            with open(config_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            vocab = meta.get("vocab", {})
            idf = meta.get("idf", [])
            if vocab:
                classifier.vectorizer.vocabulary_ = vocab
                if idf:
                    classifier.vectorizer.idf_ = np.array(idf, dtype=np.float64)
                classifier.is_fitted = True
            classifier.gb_model = joblib.load(gb_path)
            classifier.use_gb = True

        return classifier
