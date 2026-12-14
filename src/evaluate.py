"""Measure how good a model is."""
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def evaluate(model, features, labels):
    """Return accuracy, precision, recall, F1 and the confusion matrix (fake = positive class)."""
    predictions = model.predict(features)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=1, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def print_report(name, metrics):
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    print(f"\n{name}")
    print(f"  accuracy  {metrics['accuracy']:.3f}   precision {metrics['precision']:.3f}")
    print(f"  recall    {metrics['recall']:.3f}   f1        {metrics['f1']:.3f}")
    print(f"  real->real {tn}   real->fake {fp}   fake->real {fn}   fake->fake {tp}")
