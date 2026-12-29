"""Central configuration for NewsLens AI (TXT-02)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DATASET_DIR = ROOT / "dataset"

STUDENT_NAME = "Abdul Sami"
REGISTRATION = "15534"
PROJECT_ID = "TXT-02"
PROJECT_TITLE = "News Article Classification"
APP_NAME = "NewsLens AI"
COURSE = "CSC-342(L): Artificial Neural Networks and Deep Learning"
UNIVERSITY = "City University of Science and Information Technology, Peshawar"
INSTRUCTOR = "Muhammad Salman"
DATASET_URL = "https://www.tensorflow.org/datasets/catalog/ag_news_subset"

# TFDS ag_news_subset label order (verified against the TFDS catalog).
CLASS_NAMES = ["World", "Sports", "Business", "Science & Technology"]
CLASS_COLORS = ["#2563EB", "#16A34A", "#D97706", "#9333EA"]

SEED = 42
MAX_TOKENS = 30000          # vocabulary size (incl. padding + OOV)
SEQUENCE_LENGTH = 100       # fixed padded/truncated length
EMBEDDING_DIM = 128
RECURRENT_UNITS = 128
DENSE_UNITS = 64
DROPOUT = 0.4
BATCH_SIZE = 128
MAX_EPOCHS = 15
LEARNING_RATE = 1e-3

MODEL_FILES = {
    "simple_rnn": MODELS_DIR / "simple_rnn.keras",
    "lstm": MODELS_DIR / "lstm.keras",
}
MODEL_LABELS = {"simple_rnn": "Simple RNN", "lstm": "LSTM"}
