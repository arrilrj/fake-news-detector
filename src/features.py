"""Turn text into numbers with TF-IDF."""
from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer():
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_df=0.8,
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
    )
