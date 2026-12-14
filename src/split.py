"""Train / test split."""
from sklearn.model_selection import train_test_split

from .config import RANDOM_SEED, TEST_SIZE


def split_data(texts, labels, test_size=TEST_SIZE, seed=RANDOM_SEED):
    """80/20 split that keeps the real/fake ratio the same in both parts."""
    return train_test_split(texts, labels, test_size=test_size, random_state=seed, stratify=labels)
