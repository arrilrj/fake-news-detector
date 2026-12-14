"""Project-wide settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

RANDOM_SEED = 42
TEST_SIZE = 0.2
MIN_WORDS = 20          # shorter text is rejected as too little to judge
UNSURE_BELOW = 0.60     # confidence under this is shown as "uncertain"

# Label encoding used everywhere: 0 = real, 1 = fake
LABELS = {0: "real", 1: "fake"}
