"""Central configuration for the Email HAM/SPAM classifier.

All paths are relative to the repository root so the project runs
identically on any machine or CI runner.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "email.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "spam_classifier.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
DATA_REPORT_PATH = MODELS_DIR / "data_quality_report.json"
SCREENSHOTS_DIR = ROOT_DIR / "docs" / "screenshots"

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Consistent label encoding used everywhere in the project.
LABEL_MAP = {"ham": 0, "spam": 1}
INV_LABEL_MAP = {0: "ham", 1: "spam"}
POSITIVE_LABEL = "spam"  # the class we optimise for
VALID_LABELS = tuple(LABEL_MAP.keys())

# TF-IDF settings
TFIDF_MAX_FEATURES = 30_000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2

# Safety cap for user input (characters) in the app / CLI.
MAX_MESSAGE_LENGTH = 10_000
