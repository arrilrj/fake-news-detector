"""The classifiers we compare."""
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .config import RANDOM_SEED


def get_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "naive_bayes": MultinomialNB(),
        "linear_svm": LinearSVC(random_state=RANDOM_SEED),
    }
