"""Predict whether a piece of text looks fake or real."""
import math

import joblib
import numpy as np

from .config import LABELS, MIN_WORDS, MODEL_DIR, UNSURE_BELOW
from .preprocess import clean_text, count_words

_cache = {}


def _load(model_dir):
    key = str(model_dir)
    if key not in _cache:
        model_path = model_dir / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError("No trained model found. Run:  python -m src.train")
        _cache[key] = (joblib.load(model_path), joblib.load(model_dir / "vectorizer.joblib"))
    return _cache[key]


def clear_cache():
    _cache.clear()


def _word_weights(model):
    """How strongly each word pushes towards 'fake' (positive) or 'real' (negative)."""
    if hasattr(model, "coef_"):
        return model.coef_[0]
    return model.feature_log_prob_[1] - model.feature_log_prob_[0]


def _fake_probability(model, features):
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(features)[0][1])
    score = float(model.decision_function(features)[0])
    return 1 / (1 + math.exp(-score))


def predict(text, model_dir=MODEL_DIR, top_n=6):
    """Return a dict with the verdict, confidence and the words behind it."""
    if count_words(text) < MIN_WORDS:
        raise ValueError(f"Please paste at least {MIN_WORDS} words so there is enough text to judge.")

    model, vectorizer = _load(model_dir)
    features = vectorizer.transform([clean_text(text)])
    p_fake = _fake_probability(model, features)
    label = 1 if p_fake >= 0.5 else 0
    confidence = p_fake if label == 1 else 1 - p_fake

    contributions = features.toarray()[0] * _word_weights(model)
    words = vectorizer.get_feature_names_out()
    order = np.argsort(contributions)
    fake_words = [str(words[i]) for i in order[::-1][:top_n] if contributions[i] > 0]
    real_words = [str(words[i]) for i in order[:top_n] if contributions[i] < 0]

    if confidence < UNSURE_BELOW:
        verdict = "Uncertain"
    else:
        verdict = "Likely fake" if label == 1 else "Likely real"

    return {
        "verdict": verdict,
        "label": LABELS[label],
        "confidence": round(confidence, 3),
        "fake_words": fake_words,
        "real_words": real_words,
    }
