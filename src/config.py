
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

DATASET_PATH = PROCESSED_DIR / "multimodal_dataset.csv"
PREDICTIONS_PATH = OUTPUTS_DIR / "predictions.csv"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.txt"
MODEL_PATH = MODELS_DIR / "visionbrain_model.joblib"

N_SAMPLES = 900
IMAGE_SIZE = 16
RANDOM_STATE = 42
