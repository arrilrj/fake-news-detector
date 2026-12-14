"""Text cleaning.

The cleaning removes things that would let a model cheat, such as the
"(Reuters)" tag that appears in many real articles of the Kaggle dataset.
"""
import re

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
# e.g. "WASHINGTON (Reuters) - " at the start of an article
DATELINE_RE = re.compile(r"^\s*[A-Za-z .,'/-]{0,40}\((?:reuters|ap|afp)\)\s*[-\u2013\u2014]?\s*", re.IGNORECASE)
SOURCE_WORDS_RE = re.compile(r"\b(?:reuters|afp)\b", re.IGNORECASE)
NON_LETTERS_RE = re.compile(r"[^a-z\s]")
SPACES_RE = re.compile(r"\s+")


def clean_text(text):
    """Return a lowercase version of `text` with noise removed."""
    if not isinstance(text, str):
        return ""
    text = DATELINE_RE.sub("", text)
    text = URL_RE.sub(" ", text)
    text = text.lower()
    text = SOURCE_WORDS_RE.sub(" ", text)
    text = NON_LETTERS_RE.sub(" ", text)
    return SPACES_RE.sub(" ", text).strip()


def count_words(text):
    """Number of words in the raw text."""
    return len(text.split()) if isinstance(text, str) else 0
