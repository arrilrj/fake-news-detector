"""Train every model, keep the best one and save it.

Run with:  python -m src.train
"""
import json

import joblib

from .config import MODEL_DIR
from .evaluate import evaluate, print_report
from .features import build_vectorizer
from .load_data import load_dataset
from .models import get_models
from .preprocess import clean_text
from .split import split_data


def train_and_save(df=None, model_dir=MODEL_DIR, verbose=True):
    if df is None:
        df = load_dataset()
    if verbose:
        print("Data source:", df.attrs.get("source", "custom"))
        print("Articles:", len(df))

    texts = df["text"].map(clean_text)
    x_train, x_test, y_train, y_test = split_data(texts, df["label"])

    vectorizer = build_vectorizer()
    train_features = vectorizer.fit_transform(x_train)   # fit on training data only
    test_features = vectorizer.transform(x_test)

    results, trained = {}, {}
    for name, model in get_models().items():
        model.fit(train_features, y_train)
        results[name] = evaluate(model, test_features, y_test)
        trained[name] = model
        if verbose:
            print_report(name, results[name])

    best = max(results, key=lambda n: results[n]["f1"])
    if verbose:
        print(f"\nBest model: {best}")

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained[best], model_dir / "model.joblib")
    joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
    (model_dir / "metrics.json").write_text(
        json.dumps({"best": best, "results": results}, indent=2), encoding="utf-8"
    )
    return {"best": best, "results": results}


if __name__ == "__main__":
    train_and_save()
