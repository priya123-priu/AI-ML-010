"""Shared prediction helpers for the Flask application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import ID_TO_LABEL, prepare_prediction_data

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = {
    "Logistic Regression": ROOT / "models" / "logisticregression.joblib",
    "XGBoost": ROOT / "models" / "xgboost.joblib",
}


def available_models() -> list[str]:
    return [name for name, path in MODEL_FILES.items() if path.is_file()]


def load_model(name: str) -> Any:
    if name not in MODEL_FILES:
        raise ValueError("Select a supported model.")
    path = MODEL_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(f"{name} has not been trained yet. Run the training command first.")
    return joblib.load(path)


def predict_headlines(frame: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, str]:
    model = load_model(model_name)
    texts, column = prepare_prediction_data(frame)
    probabilities = model.predict_proba(texts)
    class_ids = model.named_steps["classifier"].classes_
    rows = []
    for original, text, row_probs in zip(frame[column].fillna(""), texts, probabilities):
        probability_by_id = {int(class_id): float(probability) for class_id, probability in zip(class_ids, row_probs)}
        predicted_id = max(probability_by_id, key=probability_by_id.get)
        rows.append(
            {
                "headline": str(original),
                "sentiment": ID_TO_LABEL[predicted_id],
                "confidence": probability_by_id[predicted_id],
                "negative_probability": probability_by_id.get(0, 0.0),
                "neutral_probability": probability_by_id.get(1, 0.0),
                "positive_probability": probability_by_id.get(2, 0.0),
            }
        )
    return pd.DataFrame(rows), column


def explain_logistic_prediction(text: str, sentiment: str, limit: int = 5) -> list[dict[str, object]]:
    model = load_model("Logistic Regression")
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        return []
    vector = model.named_steps["tfidf"].transform([text])
    class_index = list(classifier.classes_).index(
        next(label_id for label_id, label_name in ID_TO_LABEL.items() if label_name == sentiment)
    )
    feature_names = model.named_steps["tfidf"].get_feature_names_out()
    contributions = vector.multiply(classifier.coef_[class_index]).tocoo()
    strongest = sorted(zip(contributions.col, contributions.data), key=lambda item: abs(item[1]), reverse=True)[:limit]
    return [{"term": str(feature_names[index]), "contribution": float(value)} for index, value in strongest]
